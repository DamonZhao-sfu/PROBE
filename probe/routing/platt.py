from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import beta
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class PlattParams:
    a: float
    c: float
    c_l: float
    logit_eps: float = 1e-6

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return expit(self.a * clipped_logit(scores, self.logit_eps) + self.c)


@dataclass(frozen=True)
class CalibrationFit:
    params: Any
    ok: bool
    reason: str
    diagnostics: dict[str, Any]


def clipped_logit(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def stable_bce(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z) - y * z


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def stratified_cp_upper(
    y: np.ndarray,
    weights: np.ndarray,
    stratum_ids: np.ndarray,
    *,
    delta_cp: float = 0.05,
) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    groups = np.asarray(stratum_ids, dtype=np.int64).reshape(-1)
    uniq = np.unique(groups)
    per_stratum_delta = float(delta_cp) / max(1, uniq.size)
    upper = 0.0
    for g in uniq:
        mask = groups == g
        n_j = int(mask.sum())
        k_j = int(y[mask].sum())
        size_j = float(w[mask].sum())
        upper += size_j * clopper_pearson_upper(k_j, n_j, per_stratum_delta)
    return float(upper)


def fit_intercept(
    base_z: np.ndarray,
    weights: np.ndarray,
    target: float,
    *,
    max_doublings: int = 60,
) -> float:
    z = np.asarray(base_z, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if not 0.0 < target < float(w.sum()):
        raise ValueError("target must lie strictly between 0 and total weight")

    def residual(c: float) -> float:
        return float(np.dot(w, expit(z + c))) - target

    lo, hi = -1.0, 1.0
    for _ in range(max_doublings):
        if residual(lo) <= 0.0:
            break
        lo *= 2.0
    for _ in range(max_doublings):
        if residual(hi) >= 0.0:
            break
        hi *= 2.0
    if residual(lo) > 0.0 or residual(hi) < 0.0:
        raise RuntimeError("failed to bracket intercept")
    return float(brentq(residual, lo, hi, xtol=1e-12))


def compute_oof_scores(
    refine_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    labeled_indices: np.ndarray,
    labeled_values: np.ndarray,
    *,
    r_fold_max: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray | None, int]:
    idx = np.asarray(labeled_indices, dtype=np.int64).reshape(-1)
    y = np.asarray(labeled_values, dtype=np.int32).reshape(-1)
    counts = np.bincount(y, minlength=2)
    n_folds = min(int(r_fold_max), int(counts.min()))
    if n_folds < 2:
        return None, 0
    oof = np.zeros(idx.size, dtype=np.float64)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    for tr_pos, va_pos in splitter.split(idx, y):
        fold_scores = np.asarray(
            refine_fn(idx[tr_pos], y[tr_pos]), dtype=np.float64
        ).reshape(-1)
        oof[va_pos] = fold_scores[idx[va_pos]]
    return oof, n_folds


def fit_platt(
    f_a: np.ndarray,
    y_a: np.ndarray,
    omega_a: np.ndarray,
    stratum_ids_a: np.ndarray,
    f_l_oof: np.ndarray | None,
    y_l: np.ndarray | None,
    *,
    logit_eps: float = 1e-6,
    nu_cp: float = 0.15,
    delta_cp: float = 0.05,
) -> CalibrationFit:
    fa = np.asarray(f_a, dtype=np.float64).reshape(-1)
    ya = np.asarray(y_a, dtype=np.float64).reshape(-1)
    wa = np.asarray(omega_a, dtype=np.float64).reshape(-1)
    sa = np.asarray(stratum_ids_a, dtype=np.int64).reshape(-1)
    diag: dict[str, Any] = {"n_a": int(ya.size), "a_pos": int(ya.sum())}
    if ya.size == 0:
        return CalibrationFit(None, False, "empty_calibration_sample", diag)

    xa = clipped_logit(fa, logit_eps)
    use_l = f_l_oof is not None and y_l is not None and np.asarray(y_l).size > 0
    xl = clipped_logit(f_l_oof, logit_eps) if use_l else np.empty(0, dtype=np.float64)
    yl = (
        np.asarray(y_l, dtype=np.float64).reshape(-1)
        if use_l
        else np.empty(0, dtype=np.float64)
    )
    diag["n_l"] = int(yl.size)

    zero_pos_a = not np.any(ya > 0.5)
    all_pos_a = bool(np.all(ya > 0.5))
    if all_pos_a:
        return CalibrationFit(None, False, "all_positive_A", diag)
    if zero_pos_a and not (use_l and np.unique(yl).size == 2 and nu_cp > 0.0):
        return CalibrationFit(None, False, "zero_positive_A_without_L", diag)

    wa_norm = wa / float(wa.mean())
    scale = float(yl.size if zero_pos_a else ya.size + yl.size)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, c, c_l = theta
        loss = 0.0
        grad = np.zeros(3, dtype=np.float64)
        if not zero_pos_a:
            za = a * xa + c
            ra = wa_norm * (expit(za) - ya)
            loss += float(np.dot(wa_norm, stable_bce(za, ya)))
            grad[0] += float(np.dot(ra, xa))
            grad[1] += float(ra.sum())
        if use_l:
            zl = a * xl + c_l
            rl = expit(zl) - yl
            loss += float(stable_bce(zl, yl).sum())
            grad[0] += float(np.dot(rl, xl))
            grad[2] += float(rl.sum())
        return loss / scale, grad / scale

    bounds = [
        (0.0, None),
        (0.0, 0.0) if zero_pos_a else (None, None),
        (None, None) if use_l else (0.0, 0.0),
    ]
    res = minimize(
        objective,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000},
    )
    diag["solver_success"] = bool(res.success)
    if not res.success or not np.isfinite(res.x).all():
        return CalibrationFit(None, False, "solver_failed", diag)

    a, c, c_l = (float(v) for v in res.x)
    if zero_pos_a:
        cp_upper = stratified_cp_upper(ya, wa, sa, delta_cp=delta_cp)
        target = float(nu_cp) * cp_upper
        diag["cp_used"] = True
        diag["cp_upper"] = cp_upper
        diag["cp_target"] = target
    else:
        target = float(np.dot(wa, ya))
        diag["cp_used"] = False

    try:
        c = fit_intercept(a * xa, wa, target)
    except (RuntimeError, ValueError):
        return CalibrationFit(None, False, "intercept_failed", diag)

    diag["a"] = a
    diag["c"] = c
    diag["c_l"] = c_l
    diag["anchor_residual"] = float(np.dot(wa, expit(a * xa + c)) - target)
    params = PlattParams(a=a, c=c, c_l=c_l, logit_eps=logit_eps)
    return CalibrationFit(params, True, "cp_fallback" if zero_pos_a else "ok", diag)
