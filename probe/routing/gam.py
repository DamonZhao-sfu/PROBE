from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import SplineTransformer

from probe.routing.platt import (
    CalibrationFit,
    clipped_logit,
    fit_intercept,
    stable_bce,
    stratified_cp_upper,
)


@dataclass(frozen=True)
class GamParams:
    theta: np.ndarray
    shift: float
    spline: Any = field(repr=False)
    logit_eps: float = 1e-6
    clip: float = 12.0

    def _basis(self, scores: np.ndarray, in_l: np.ndarray | None = None) -> np.ndarray:
        x = np.clip(
            clipped_logit(scores, self.logit_eps), -self.clip, self.clip
        ).reshape(-1, 1)
        b = self.spline.transform(x)
        ind = (
            np.zeros((x.shape[0], 1), dtype=np.float64)
            if in_l is None
            else np.asarray(in_l, dtype=np.float64).reshape(-1, 1)
        )
        return np.hstack([b, ind])

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return expit(self._basis(scores) @ self.theta + self.shift)


def fit_gam(
    f_a: np.ndarray,
    y_a: np.ndarray,
    omega_a: np.ndarray,
    stratum_ids_a: np.ndarray,
    f_l_oof: np.ndarray | None,
    y_l: np.ndarray | None,
    *,
    logit_eps: float = 1e-6,
    ridge: float = 1.0,
    n_knots: int = 8,
    clip: float = 12.0,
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

    use_l = f_l_oof is not None and y_l is not None and np.asarray(y_l).size > 0
    yl = (
        np.asarray(y_l, dtype=np.float64).reshape(-1)
        if use_l
        else np.empty(0, dtype=np.float64)
    )
    zero_pos_a = not np.any(ya > 0.5)
    if bool(np.all(ya > 0.5)):
        return CalibrationFit(None, False, "all_positive_A", diag)
    if zero_pos_a and not (use_l and np.unique(yl).size == 2 and nu_cp > 0.0):
        return CalibrationFit(None, False, "zero_positive_A_without_L", diag)

    wa_norm = wa / float(wa.mean())
    if use_l:
        f_all = np.concatenate([fa, np.asarray(f_l_oof, dtype=np.float64).reshape(-1)])
        y_all = np.concatenate([ya, yl])
        w_all = np.concatenate([wa_norm, np.ones(yl.size, dtype=np.float64)])
        l_all = np.concatenate(
            [np.zeros(ya.size, dtype=np.float64), np.ones(yl.size, dtype=np.float64)]
        )
    else:
        f_all, y_all, w_all = fa, ya, wa_norm
        l_all = np.zeros(ya.size, dtype=np.float64)

    x_all = np.clip(clipped_logit(f_all, logit_eps), -clip, clip).reshape(-1, 1)
    eff_knots = int(max(3, min(n_knots, max(3, np.unique(x_all).size))))
    spline = SplineTransformer(
        n_knots=eff_knots,
        degree=3,
        extrapolation="linear",
        include_bias=True,
        knots="uniform",
    ).fit(x_all)
    proto = GamParams(
        theta=np.zeros(1), shift=0.0, spline=spline, logit_eps=logit_eps, clip=clip
    )
    design = proto._basis(f_all, l_all)
    n_basis = design.shape[1] - 1
    mu = np.zeros(design.shape[1], dtype=np.float64)
    mu[:n_basis] = np.linspace(-clip, clip, n_basis)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        z = design @ theta
        loss = float(
            np.dot(w_all, stable_bce(z, y_all))
            + 0.5 * ridge * np.sum((theta - mu) ** 2)
        )
        grad = design.T @ (w_all * (expit(z) - y_all)) + ridge * (theta - mu)
        return loss, grad

    res = minimize(objective, x0=mu, jac=True, method="L-BFGS-B")
    diag["solver_success"] = bool(res.success)
    if not res.success or not np.isfinite(res.x).all():
        return CalibrationFit(None, False, "solver_failed", diag)

    theta = np.asarray(res.x, dtype=np.float64)
    za = proto._basis(fa) @ theta
    if zero_pos_a:
        cp_upper = stratified_cp_upper(ya, wa, sa, delta_cp=delta_cp)
        target = float(nu_cp) * cp_upper
        diag["cp_used"] = True
    else:
        target = float(np.dot(wa, ya))
        diag["cp_used"] = False

    try:
        shift = fit_intercept(za, wa, target)
    except (RuntimeError, ValueError):
        return CalibrationFit(None, False, "intercept_failed", diag)

    params = GamParams(
        theta=theta, shift=shift, spline=spline, logit_eps=logit_eps, clip=clip
    )
    return CalibrationFit(params, True, "cp_fallback" if zero_pos_a else "ok", diag)
