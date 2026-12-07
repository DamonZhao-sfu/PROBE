from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from probe.config import RefinementConfig
from probe.refinement.graph import row_normalize


@dataclass(frozen=True)
class RefinementResult:
    proxy_scores: np.ndarray
    corrected_scores: np.ndarray
    refined_scores: np.ndarray
    refined_labels: np.ndarray
    lr_fit_s: float
    lr_predict_s: float
    propagation_s: float


def fit_logistic_proxy(
    embeddings: np.ndarray,
    labeled_indices: np.ndarray,
    labeled_values: np.ndarray,
    *,
    c_lr: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    x = np.asarray(embeddings, dtype=np.float64)
    idx = np.asarray(labeled_indices, dtype=np.int64).reshape(-1)
    y = np.asarray(labeled_values, dtype=np.int32).reshape(-1)
    n = x.shape[0]
    classes = np.unique(y)
    if classes.size < 2:
        val = 0.5 if classes.size == 0 else float(classes[0])
        return np.full(n, val, dtype=np.float64), 0.0, 0.0

    t0 = time.perf_counter()
    model = LogisticRegression(
        C=float(c_lr), class_weight="balanced", max_iter=1000, solver="lbfgs"
    )
    model.fit(x[idx], y)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = model.predict_proba(x)
    pos_col = list(model.classes_).index(1)
    scores = proba[:, pos_col].astype(np.float64)
    pred_s = time.perf_counter() - t1
    return scores, fit_s, pred_s


def refine_scores(
    embeddings: np.ndarray,
    graph: csr_matrix,
    labeled_indices: np.ndarray,
    labeled_values: np.ndarray,
    config: RefinementConfig | None = None,
) -> RefinementResult:
    cfg = config or RefinementConfig()
    idx = np.asarray(labeled_indices, dtype=np.int64).reshape(-1)
    y_l = np.asarray(labeled_values, dtype=np.float64).reshape(-1)
    n = int(embeddings.shape[0])

    z, fit_s, pred_s = fit_logistic_proxy(
        embeddings, idx, labeled_values, c_lr=cfg.c_lr
    )

    t0 = time.perf_counter()
    p_mat = row_normalize(graph)

    residual = np.zeros(n, dtype=np.float64)
    residual_l = y_l - z[idx]
    residual[idx] = residual_l
    for _ in range(cfg.t1):
        residual = cfg.beta * (p_mat @ residual)
        residual[idx] = residual_l

    f0 = np.clip(z + residual, 0.0, 1.0)
    f0[idx] = y_l

    f = f0.copy()
    for _ in range(cfg.t2):
        f = (1.0 - cfg.gamma) * f0 + cfg.gamma * (p_mat @ f)
        f[idx] = y_l
    prop_s = time.perf_counter() - t0

    y_refined = (f >= cfg.theta_ref).astype(bool)
    return RefinementResult(
        proxy_scores=z,
        corrected_scores=f0,
        refined_scores=f,
        refined_labels=y_refined,
        lr_fit_s=fit_s,
        lr_predict_s=pred_s,
        propagation_s=prop_s,
    )
