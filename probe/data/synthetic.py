from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticWorkload:
    name: str
    operator: str
    modality: str
    features: np.ndarray
    ce_scores: np.ndarray
    bi_features: np.ndarray
    bi_query: np.ndarray
    bi_scores: np.ndarray
    filter_probs: np.ndarray
    llm_labels: np.ndarray
    ground_truth: np.ndarray


def _make_multi_cluster_workload(
    name: str,
    *,
    operator: str,
    modality: str,
    n: int,
    positive_rate: float,
    n_clusters: int = 3,
    dim: int = 16,
    llm_noise: float = 0.02,
    seed: int = 0,
) -> SyntheticWorkload:
    rng = np.random.default_rng(seed)
    n_pos = max(n_clusters * 2, int(round(n * positive_rate)))
    n_pos = min(n_pos, n - 4)
    n_neg = n - n_pos

    neg_centers = rng.normal(0.0, 1.0, size=(4, dim))
    neg_assign = rng.integers(0, 4, size=n_neg)
    x_neg = neg_centers[neg_assign] + rng.normal(0.0, 0.45, size=(n_neg, dim))

    pos_centers = rng.normal(0.0, 1.0, size=(n_clusters, dim))
    pos_centers += 2.2 * np.eye(n_clusters, dim)
    pos_parts: list[np.ndarray] = []
    base = n_pos // n_clusters
    for c in range(n_clusters):
        cnt = base + (1 if c < n_pos % n_clusters else 0)
        pos_parts.append(pos_centers[c] + rng.normal(0.0, 0.25, size=(cnt, dim)))
    x_pos = np.vstack(pos_parts)

    x = np.vstack([x_neg, x_pos])
    gt = np.concatenate(
        [np.zeros(n_neg, dtype=bool), np.ones(n_pos, dtype=bool)]
    )
    perm = rng.permutation(n)
    x = x[perm]
    gt = gt[perm]

    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    llm = gt.copy()
    flip_pos = rng.random(n) < llm_noise
    flip_neg = rng.random(n) < (llm_noise * 0.2)
    llm = np.where(gt, np.where(flip_pos, False, True), np.where(flip_neg, True, False))

    pos_dir = x[gt].mean(axis=0)
    pos_dir = pos_dir / max(float(np.linalg.norm(pos_dir)), 1e-12)
    ce_scores = (
        2.5 * (x @ pos_dir)
        + np.where(gt, rng.uniform(0.3, 1.8, size=n), rng.normal(0.0, 0.45, size=n))
    ).astype(np.float64)

    bi_proj = rng.normal(0.0, 1.0, size=(dim, dim))
    bi_x = x @ bi_proj + rng.normal(0.0, 0.35, size=(n, dim))
    bi_x = bi_x / np.maximum(np.linalg.norm(bi_x, axis=1, keepdims=True), 1e-12)
    bi_q = bi_x[gt].mean(axis=0)
    bi_q = bi_q / max(float(np.linalg.norm(bi_q)), 1e-12)
    bi_scores = (bi_x @ bi_q).astype(np.float64)

    filter_probs = np.clip(
        1.0 / (1.0 + np.exp(-2.0 * (bi_scores - np.median(bi_scores)))),
        1e-4,
        1.0 - 1e-4,
    )

    return SyntheticWorkload(
        name=name,
        operator=operator,
        modality=modality,
        features=x.astype(np.float32),
        ce_scores=ce_scores,
        bi_features=bi_x.astype(np.float32),
        bi_query=bi_q.astype(np.float32),
        bi_scores=bi_scores,
        filter_probs=filter_probs,
        llm_labels=llm.astype(np.int32),
        ground_truth=gt,
    )


def build_smoke_workloads(
    kind: str = "main", seed: int = 0
) -> list[SyntheticWorkload]:
    if kind == "low_selectivity":
        specs = [
            ("cars_q7", "filter", "text+image", 240, 0.15, 2),
            ("ecomm_q6", "join", "text+image", 240, 0.20, 2),
            ("movie_q5", "join", "text", 240, 0.45, 2),
        ]
    else:
        specs = [
            ("mmqa_q2a", "join", "text+image", 300, 0.025, 3),
            ("ecomm_q13", "filter", "text+image", 280, 0.030, 3),
            ("cars_q3", "filter", "text+image", 260, 0.045, 2),
            ("lro_202", "join", "text", 260, 0.030, 3),
        ]
    return [
        _make_multi_cluster_workload(
            name,
            operator=op,
            modality=mod,
            n=n,
            positive_rate=rate,
            n_clusters=k_cl,
            seed=seed + idx * 17,
        )
        for idx, (name, op, mod, n, rate, k_cl) in enumerate(specs)
    ]
