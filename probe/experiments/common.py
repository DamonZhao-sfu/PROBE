from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from probe.config import RuntimeConfig, load_json_config
from probe.data.synthetic import SyntheticWorkload, build_smoke_workloads
from probe.data.workloads import LoadedWorkload, load_workload
from probe.oracle.client import (
    FILTER_SYSTEM_PROMPT,
    JOIN_SYSTEM_PROMPT,
    OpenAIOracleRequest,
    OracleSession,
)
from probe.representations.bi_encoder import encode_bi_encoder
from probe.representations.cross_encoder import (
    SUPPORTED_CE_MODELS,
    CrossEncoderConfig,
    encode_cross_encoder,
)
from probe.representations.features import project_pca_features


@dataclass
class WorkloadBundle:
    name: str
    operator: str
    modality: str
    n: int
    ground_truth: np.ndarray
    keys: list[Any] | None
    ground_truth_keys: set[Any] | None
    probe_features: np.ndarray
    probe_scores: np.ndarray
    baseline_features: np.ndarray
    baseline_query: np.ndarray
    baseline_cosine: np.ndarray
    filter_probs: np.ndarray | None
    messages: list[Any] | None
    embedding_seconds: float
    llm_labels: np.ndarray | None
    runtime_cfg: RuntimeConfig
    loaded: LoadedWorkload | None = None

    def make_oracle(
        self,
        *,
        preparation_limit: int | None = None,
        model: str | None = None,
        oracle_url: str | None = None,
    ) -> OracleSession:
        sys_prompt = (
            FILTER_SYSTEM_PROMPT if self.operator == "filter" else JOIN_SYSTEM_PROMPT
        )
        if self.llm_labels is not None:
            labels = self.llm_labels

            def _sim_label(ids: Sequence[int]) -> list[int]:
                return [int(labels[int(i)]) for i in ids]

            return OracleSession(
                self.n,
                preparation_limit=preparation_limit,
                label_fn=_sim_label,
                system_prompt=sys_prompt,
            )
        assert self.messages is not None
        msgs = dict(enumerate(self.messages))
        mdl = model or self.runtime_cfg.expert_model
        url = oracle_url or self.runtime_cfg.oracle_url
        return OracleSession(
            self.n,
            preparation_limit=preparation_limit,
            request_factory=lambda: OpenAIOracleRequest(
                msgs,
                model=mdl,
                base_url=url,
                system_prompt=sys_prompt,
                timeout=self.runtime_cfg.timeout_s,
            ),
            concurrency=self.runtime_cfg.concurrency,
            system_prompt=sys_prompt,
        )

    def score_f1(self, predictions: np.ndarray) -> float:
        pred = np.asarray(predictions, dtype=bool).reshape(-1)
        if self.keys is not None and self.ground_truth_keys is not None:
            return key_set_f1(self.keys, pred, self.ground_truth_keys)
        return binary_f1(self.ground_truth, pred)


def binary_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    y = np.asarray(truth, dtype=bool).reshape(-1)
    p = np.asarray(prediction, dtype=bool).reshape(-1)
    tp = int(np.count_nonzero(y & p))
    den = int(np.count_nonzero(y) + np.count_nonzero(p))
    return 2.0 * tp / den if den > 0 else 0.0


def key_set_f1(
    keys: Sequence[Any], prediction: np.ndarray, ground_truth_keys: set[Any]
) -> float:
    pred_keys = {k for k, keep in zip(keys, prediction.tolist()) if keep}
    tp = len(pred_keys & ground_truth_keys)
    den = len(pred_keys) + len(ground_truth_keys)
    return 2.0 * tp / den if den > 0 else 0.0


def geometric_mean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        return 0.0
    if any(v <= 0.0 or not math.isfinite(v) for v in vals):
        return 0.0
    return math.exp(statistics.mean(math.log(v) for v in vals))


def expected_calibration_error(
    truth: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> float:
    y = np.asarray(truth, dtype=np.float64).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.size == 0:
        return float("nan")
    bins = np.minimum((np.clip(p, 0.0, 1.0) * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if np.any(mask):
            ece += abs(float(y[mask].mean()) - float(p[mask].mean())) * (
                float(np.count_nonzero(mask)) / float(y.size)
            )
    return float(ece)


def paired_stratified_bootstrap(
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    seed_draws: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    y = np.asarray(truth, dtype=bool).reshape(-1)
    arms = {k: np.asarray(v, dtype=bool) for k, v in predictions.items()}
    n_seeds = next(iter(arms.values())).shape[0]
    rng = np.random.default_rng(int(seed))
    if seed_draws is None:
        seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    strata = [np.flatnonzero(y), np.flatnonzero(~y)]
    matrix = np.concatenate(list(arms.values()), axis=0)
    patterns = []
    for indices in strata:
        if indices.size == 0:
            patterns.append((np.zeros((0, matrix.shape[0])), np.zeros(0), 0))
            continue
        packed = np.packbits(matrix[:, indices].T, axis=1)
        unique, counts = np.unique(packed, axis=0, return_counts=True)
        bits = np.unpackbits(unique, axis=1)[:, : matrix.shape[0]].astype(float)
        patterns.append((bits, counts, int(indices.size)))

    draws = {name: np.empty(n_boot, dtype=np.float64) for name in arms}
    n_arms = len(arms)
    for b in range(n_boot):
        s_idx = seed_draws[b]
        totals = []
        for bits, counts, size in patterns:
            if size == 0:
                totals.append(np.zeros(matrix.shape[0], dtype=np.float64))
            else:
                sampled = rng.multinomial(size, counts / size)
                totals.append(sampled @ bits)
        tp = totals[0].reshape(n_arms, n_seeds)
        fp = totals[1].reshape(n_arms, n_seeds)
        den = float(y.sum()) + tp + fp
        f1 = np.divide(2.0 * tp, den, out=np.zeros_like(tp), where=den > 0.0)
        for i, name in enumerate(arms):
            draws[name][b] = float(f1[i, s_idx].mean())
    return draws


def bootstrap_summary(
    draws: dict[str, np.ndarray], *, focus: str = "PROBE"
) -> dict[str, dict[str, Any]]:
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in draws.items()}
    out: dict[str, dict[str, Any]] = {}
    for name, arr in arrays.items():
        lo, hi = np.quantile(arr, [0.025, 0.975])
        entry: dict[str, Any] = {"ci95": [float(lo), float(hi)]}
        if name != focus and focus in arrays:
            d_lo, d_hi = np.quantile(arrays[focus] - arr, [0.025, 0.975])
            entry["diff_ci95"] = [float(d_lo), float(d_hi)]
            entry["significant"] = bool(d_lo > 0.0 or d_hi < 0.0)
        out[name] = entry
    return out


def _bundle_from_synthetic(
    w: SyntheticWorkload, runtime_cfg: RuntimeConfig
) -> WorkloadBundle:
    return WorkloadBundle(
        name=w.name,
        operator=w.operator,
        modality=w.modality,
        n=int(w.features.shape[0]),
        ground_truth=w.ground_truth,
        keys=None,
        ground_truth_keys=None,
        probe_features=w.features,
        probe_scores=w.ce_scores,
        baseline_features=w.bi_features,
        baseline_query=w.bi_query,
        baseline_cosine=w.bi_scores,
        filter_probs=w.filter_probs,
        messages=None,
        embedding_seconds=0.01,
        llm_labels=w.llm_labels,
        runtime_cfg=runtime_cfg,
    )


def _bundle_from_real(
    query: str,
    runtime_cfg: RuntimeConfig,
    *,
    representation_model: str | None = None,
    pca_dim: int = 256,
) -> WorkloadBundle:
    loaded = load_workload(query, runtime_cfg.data_dir, runtime_cfg.lro_dir)
    rep_model = representation_model or runtime_cfg.representation_model
    t0 = time.perf_counter()
    if rep_model in SUPPORTED_CE_MODELS:
        left = (
            [{"text": loaded.prompt, "image": None} for _ in loaded.right_contents]
            if loaded.left_contents is None
            else loaded.left_contents
        )
        scores, hidden = encode_cross_encoder(
            left,
            loaded.right_contents,
            loaded.prompt,
            CrossEncoderConfig(model=rep_model, device=runtime_cfg.device),
        )
        probe_features = project_pca_features(hidden, dim=pca_dim)
    else:
        scores, probe_features, _ = encode_bi_encoder(
            loaded.left_contents,
            loaded.right_contents,
            loaded.prompt,
            rep_model,
            device=runtime_cfg.device,
        )
    emb_s = time.perf_counter() - t0

    baselines_cfg = load_json_config("baselines.json")
    base_model = baselines_cfg["embedding_models"][
        "multimodal" if "image" in loaded.modality else "text"
    ]
    base_cos, base_feats, base_query = encode_bi_encoder(
        loaded.left_contents,
        loaded.right_contents,
        loaded.prompt,
        base_model,
        device=runtime_cfg.device,
    )
    return WorkloadBundle(
        name=loaded.name,
        operator=loaded.operator,
        modality=loaded.modality,
        n=len(loaded.messages),
        ground_truth=loaded.ground_truth_mask,
        keys=loaded.keys,
        ground_truth_keys=loaded.ground_truth_keys,
        probe_features=probe_features,
        probe_scores=scores.astype(np.float64),
        baseline_features=base_feats,
        baseline_query=base_query,
        baseline_cosine=base_cos.astype(np.float64),
        filter_probs=None,
        messages=loaded.messages,
        embedding_seconds=emb_s,
        llm_labels=None,
        runtime_cfg=runtime_cfg,
        loaded=loaded,
    )


def load_experiment_workloads(
    mode: str,
    runtime_cfg: RuntimeConfig,
    *,
    kind: str = "main",
    queries: Sequence[str] | None = None,
    representation_model: str | None = None,
    seed: int = 0,
) -> list[WorkloadBundle]:
    if mode == "smoke":
        bundles = [
            _bundle_from_synthetic(w, runtime_cfg)
            for w in build_smoke_workloads(kind=kind, seed=seed)
        ]
        if queries:
            wanted = set(queries)
            bundles = [b for b in bundles if b.name in wanted]
        return bundles

    wl_cfg = load_json_config("workloads.json")
    default_list = (
        wl_cfg["low_selectivity_queries"]
        if kind == "low_selectivity"
        else wl_cfg["main_queries"]
    )
    selected = list(queries) if queries else list(default_list)
    return [
        _bundle_from_real(
            q, runtime_cfg, representation_model=representation_model
        )
        for q in selected
    ]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
