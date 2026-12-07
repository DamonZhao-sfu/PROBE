from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _calibration_indices(
    scores: np.ndarray,
    bins: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    count: int | None = None,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.size
    if n == 0 or fraction <= 0.0:
        return np.zeros(0, dtype=np.int64)
    total = min(n, max(1, int(fraction * n))) if count is None else min(n, int(count))
    bucket = np.clip(np.searchsorted(bins, scores, side="right") - 1, 0, len(bins) - 2)
    groups = [np.flatnonzero(bucket == i) for i in range(len(bins) - 1)]
    exact = np.array([len(g) * total / n for g in groups], dtype=np.float64)
    take = np.floor(exact).astype(int)
    rem = total - int(take.sum())
    for i in np.argsort(-(exact - take), kind="stable")[:rem]:
        take[i] += 1
    picks = [
        rng.choice(g, size=k, replace=False)
        for g, k in zip(groups, take.tolist())
        if k > 0
    ]
    return np.concatenate(picks).astype(np.int64) if picks else np.zeros(0, dtype=np.int64)


def run_scaledoc_upstream(
    *,
    source_root: Path,
    doc_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    label_fn,
    target: float = 0.9,
    calib_fraction: float = 0.05,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    src = source_root.resolve() / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    models = _load_module("probe_scaledoc_model", src / "model.py")
    sampling = _load_module("probe_scaledoc_sampling", src / "utils/sample.py")
    cascade_mod = _load_module("probe_scaledoc_cascade", src / "cascade.py")

    docs = np.asarray(doc_embeddings, dtype=np.float32)
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    n = docs.shape[0]
    counts = np.bincount(train_labels.astype(int), minlength=2)
    if counts.min() < 2 or int(0.7 * len(train_ids)) < 2:
        full = label_fn(list(range(n)), "fallback").astype(bool)
        return full, {"status": "insufficient_training_full_oracle"}

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    td = torch.as_tensor(docs[train_ids], device=dev)
    tq = torch.as_tensor(query, device=dev).expand(len(train_ids), -1)
    data = TensorDataset(
        torch.stack([td, tq], dim=1),
        torch.as_tensor(train_labels, dtype=torch.float32, device=dev).unsqueeze(1),
        torch.as_tensor(train_ids, device=dev).unsqueeze(1),
    )
    train_ds, valid_ds, _ = sampling.aug_split(data, int(0.7 * len(train_ids)), 3)
    if len(train_ds) == 0 or len(valid_ds) == 0:
        full = label_fn(list(range(n)), "fallback").astype(bool)
        return full, {"status": "empty_split_full_oracle"}

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=128, shuffle=False)
    encoder = models.Encoder(docs.shape[1]).to(dev)
    for phase, (weights, epochs) in enumerate(
        zip([(0.0, 0.0, 1.0), (0.2, 0.8, 0.0)], (50, 30))
    ):
        loss_fn = models.ContrastiveLoss(*weights).to(dev)
        opt = torch.optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-4)
        best = float("inf")
        best_state = None
        for _ in range(epochs):
            encoder.train()
            for inputs, y, _ in train_loader:
                opt.zero_grad()
                val, *_ = loss_fn(encoder(inputs[:, 1], True), encoder(inputs[:, 0], True), y)
                val.backward()
                opt.step()
            encoder.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, y, _ in valid_loader:
                    val, *_ = loss_fn(encoder(inputs[:, 1], True), encoder(inputs[:, 0], True), y)
                    val_loss += float(val)
            val_loss /= len(valid_loader)
            if phase == 0 and np.isfinite(val_loss) and val_loss < best:
                best = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
        if phase == 0 and best_state is not None:
            encoder.load_state_dict(best_state)

    encoder.eval()
    score_chunks: list[np.ndarray] = []
    with torch.no_grad():
        qe = encoder(torch.as_tensor(query, device=dev).unsqueeze(0), False)
        for i in range(0, n, 128):
            de = encoder(torch.as_tensor(docs[i : i + 128], device=dev), False)
            score_chunks.append(
                torch.nn.functional.cosine_similarity(de, qe, dim=1).cpu().numpy()
            )
    scores = np.concatenate(score_chunks)

    pool = np.setdiff1d(np.arange(n, dtype=np.int64), train_ids)
    rng = np.random.default_rng(seed)
    _, bins = np.histogram(scores[pool], bins=64)
    sampled = _calibration_indices(
        scores[pool], bins, calib_fraction, rng, count=min(len(pool), int(calib_fraction * n))
    )
    cal_y = label_fn(pool[sampled].tolist(), "calibration")
    pos_h, _ = np.histogram(scores[pool][sampled[cal_y == 1]], bins=bins)
    neg_h, _ = np.histogram(scores[pool][sampled[cal_y == 0]], bins=bins)
    pos_h = pos_h + rng.choice([0.0, 0.1, 0.2], size=pos_h.shape, p=[0.6, 0.3, 0.1])
    neg_h = neg_h + rng.choice([0.0, 0.1, 0.2], size=neg_h.shape, p=[0.6, 0.3, 0.1])
    _, neg_s = cascade_mod.smooth_distr(bins, neg_h, window_size=5)
    _, pos_s = cascade_mod.smooth_distr(bins, pos_h, window_size=5)
    centers = (bins[:-1] + bins[1:]) / 2.0
    steps = bins[::2]
    lo, hi, _ = cascade_mod.select_sim_filterB(
        steps, centers, pos_s, neg_s, bins[0], bins[-1], target
    )
    lo = bins[max(0, int(np.where(steps == lo)[0][0]) * 2 - 1)]
    hi = bins[min(len(bins) - 1, int(np.where(steps == hi)[0][0]) * 2 + 1)]

    dec = np.where(scores[pool] < lo, 0, np.where(scores[pool] >= hi, 1, -1))
    amb = np.flatnonzero(dec == -1)
    if amb.size > 0:
        dec[amb] = label_fn(pool[amb].tolist(), "fallback")
    dec[sampled] = cal_y
    mask = np.zeros(n, dtype=bool)
    mask[pool] = dec == 1
    mask[train_ids] = train_labels == 1
    return mask, {"status": "upstream", "lower": float(lo), "upper": float(hi)}


def run_scaledoc_smoke(
    *,
    doc_embeddings: np.ndarray,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    label_fn,
    target: float = 0.9,
    calib_fraction: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    from sklearn.neural_network import MLPClassifier

    docs = np.asarray(doc_embeddings, dtype=np.float64)
    n = docs.shape[0]
    if np.unique(train_labels).size < 2:
        full = label_fn(list(range(n)), "fallback").astype(bool)
        return full, {"status": "insufficient_training_full_oracle"}

    clf = MLPClassifier(
        hidden_layer_sizes=(64,), max_iter=500, random_state=int(seed)
    )
    clf.fit(docs[train_ids], train_labels)
    pos_col = list(clf.classes_).index(1)
    scores = clf.predict_proba(docs)[:, pos_col]

    pool = np.setdiff1d(np.arange(n, dtype=np.int64), train_ids)
    rng = np.random.default_rng(seed)
    n_cal = min(pool.size, max(1, int(calib_fraction * n)))
    cal_pos = rng.choice(pool.size, size=n_cal, replace=False)
    cal_y = label_fn(pool[cal_pos].tolist(), "calibration")

    grid = np.linspace(0.0, 1.0, 21)
    best_lo, best_hi = 0.0, 1.0
    best_amb = n + 1
    sc_cal = scores[pool[cal_pos]]
    for lo in grid:
        for hi in grid:
            if hi < lo:
                continue
            pred_pos = sc_cal >= hi
            pred_amb = (sc_cal >= lo) & (sc_cal < hi)
            final_cal = np.where(pred_amb, cal_y == 1, pred_pos)
            tp = int(np.count_nonzero(final_cal & (cal_y == 1)))
            den = int(final_cal.sum() + (cal_y == 1).sum())
            f1 = 2.0 * tp / den if den > 0 else 1.0
            amb_count = int(np.count_nonzero((scores[pool] >= lo) & (scores[pool] < hi)))
            if f1 >= target and amb_count < best_amb:
                best_lo, best_hi, best_amb = float(lo), float(hi), amb_count

    dec = np.where(scores[pool] < best_lo, 0, np.where(scores[pool] >= best_hi, 1, -1))
    amb = np.flatnonzero(dec == -1)
    if amb.size > 0:
        dec[amb] = label_fn(pool[amb].tolist(), "fallback")
    dec[cal_pos] = cal_y
    mask = np.zeros(n, dtype=bool)
    mask[pool] = dec == 1
    mask[train_ids] = train_labels == 1
    return mask, {"status": "smoke_mlp", "lower": best_lo, "upper": best_hi}
