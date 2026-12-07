from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from probe.config import SamplingConfig
from probe.sampling.sas import selectivity_adaptive_sample


def sample_uniform(
    n_candidates: int,
    label_ids: Callable[[Sequence[int]], np.ndarray],
    budget: int,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(max(0, int(budget)), int(n_candidates))
    if k == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)
    rng = np.random.default_rng(int(seed))
    ids = np.sort(rng.choice(n_candidates, size=k, replace=False).astype(np.int64))
    labels = np.asarray(label_ids(ids.tolist()), dtype=np.int32).reshape(-1)
    return ids, labels


def sample_top_k(
    scores: np.ndarray,
    label_ids: Callable[[Sequence[int]], np.ndarray],
    budget: int,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    k = min(max(0, int(budget)), scores.size)
    if k == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)
    ids = np.argsort(-scores, kind="stable")[:k].astype(np.int64)
    labels = np.asarray(label_ids(ids.tolist()), dtype=np.int32).reshape(-1)
    return ids, labels


def sample_stratified_neyman(
    scores: np.ndarray,
    label_ids: Callable[[Sequence[int]], np.ndarray],
    budget: int,
    *,
    m_train: int = 10,
    f_pilot: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = SamplingConfig(
        m_train=m_train,
        f_pilot=f_pilot,
        policy="stratified",
        seed=seed,
    )
    res = selectivity_adaptive_sample(scores, label_ids, budget, cfg)
    return res.labeled_indices, res.labeled_values


def sample_uqe_active(
    embeddings: np.ndarray,
    label_ids: Callable[[Sequence[int]], np.ndarray],
    budget: int,
    *,
    batch_size: int = 16,
    c_lr: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    target = min(max(0, int(budget)), n)
    if target == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)

    rng = np.random.default_rng(int(seed))
    scores_init = rng.uniform(0.0, 1.0, size=n)
    sampled = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=np.int32)
    p1: np.ndarray | None = None
    b = max(1, int(batch_size))

    while int(sampled.sum()) < target:
        scores_now = (p1 if p1 is not None else scores_init).copy()
        scores_now[sampled] = -np.inf
        b_t = min(b, target - int(sampled.sum()))
        batch = np.argsort(-scores_now, kind="stable")[:b_t].astype(np.int64)
        batch_y = np.asarray(label_ids(batch.tolist()), dtype=np.int32).reshape(-1)
        sampled[batch] = True
        labels[batch] = batch_y

        obs = labels[sampled]
        if obs.size >= 4 and np.any(obs == 1) and np.any(obs == 0):
            idx = np.flatnonzero(sampled)
            model = LogisticRegression(C=float(c_lr), max_iter=1000)
            model.fit(x[idx], labels[idx])
            pos_col = list(model.classes_).index(1)
            p1 = model.predict_proba(x)[:, pos_col]

    idx = np.flatnonzero(sampled).astype(np.int64)
    return idx, labels[idx].copy()
