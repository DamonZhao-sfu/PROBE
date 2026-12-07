from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from probe.config import CalibrationConfig
from probe.routing.calibration_sample import draw_calibration_sample
from probe.routing.gam import fit_gam
from probe.routing.platt import CalibrationFit, compute_oof_scores, fit_platt
from probe.routing.router import select_routing_set


@dataclass(frozen=True)
class CascadeResult:
    final_labels: np.ndarray
    calib_indices: np.ndarray
    routed_indices: np.ndarray
    probabilities: np.ndarray | None
    status: str
    diagnostics: dict[str, Any]


def run_calibrated_cascade(
    *,
    refined_scores: np.ndarray,
    refined_labels: np.ndarray,
    labeled_indices: np.ndarray,
    labeled_values: np.ndarray,
    refine_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    label_ids: Callable[[Sequence[int], str], np.ndarray],
    budget_a: int,
    config: CalibrationConfig | None = None,
) -> CascadeResult:
    cfg = config or CalibrationConfig()
    f = np.asarray(refined_scores, dtype=np.float64).reshape(-1)
    y_ref = np.asarray(refined_labels, dtype=bool).reshape(-1)
    n = f.size
    l_idx = np.asarray(labeled_indices, dtype=np.int64).reshape(-1)
    l_y = np.asarray(labeled_values, dtype=np.int32).reshape(-1)

    known_mask = np.zeros(n, dtype=bool)
    known_y = np.zeros(n, dtype=np.int32)
    known_mask[l_idx] = True
    known_y[l_idx] = l_y

    pool = np.flatnonzero(~known_mask)
    rng = np.random.default_rng(int(cfg.seed))

    t0 = time.perf_counter()
    sample = draw_calibration_sample(
        pool, f, budget_a, n_bin=cfg.n_bin, eps_a=cfg.eps_a, rng=rng
    )
    a_idx = sample.indices
    if a_idx.size > 0:
        a_y = np.asarray(label_ids(a_idx.tolist(), "A"), dtype=np.int32).reshape(-1)
        known_mask[a_idx] = True
        known_y[a_idx] = a_y
    else:
        a_y = np.zeros(0, dtype=np.int32)
    sample_s = time.perf_counter() - t0

    y_hat = y_ref.copy()
    y_hat[known_mask] = known_y[known_mask] == 1

    diag: dict[str, Any] = {
        "n_L": int(l_idx.size),
        "n_A": int(a_idx.size),
        "n_D": 0,
        "n_strata": int(sample.stratum_sizes.size),
        "calib_sample_s": sample_s,
        "calib_fit_s": 0.0,
        "route_s": 0.0,
    }

    unverified = np.flatnonzero(~known_mask)
    if a_idx.size == 0 or unverified.size == 0:
        return CascadeResult(
            final_labels=y_hat,
            calib_indices=a_idx,
            routed_indices=np.zeros(0, dtype=np.int64),
            probabilities=None,
            status="skipped",
            diagnostics=diag,
        )

    t1 = time.perf_counter()
    if cfg.calibrator == "none":
        fit = CalibrationFit(params=None, ok=True, reason="uncalibrated", diagnostics={})
        probs_all = np.clip(f, 0.0, 1.0)
        n_folds = 0
    else:
        f_oof, n_folds = compute_oof_scores(
            refine_fn, l_idx, l_y, r_fold_max=cfg.r_fold_max, seed=cfg.seed
        )
        if cfg.calibrator == "gam":
            fit = fit_gam(
                f[a_idx],
                a_y,
                sample.weights,
                sample.stratum_ids,
                f_oof,
                l_y if f_oof is not None else None,
                logit_eps=cfg.logit_eps,
                ridge=cfg.gam_ridge,
                n_knots=cfg.gam_knots,
                nu_cp=cfg.nu_cp,
                delta_cp=cfg.delta_cp,
            )
        else:
            fit = fit_platt(
                f[a_idx],
                a_y,
                sample.weights,
                sample.stratum_ids,
                f_oof,
                l_y if f_oof is not None else None,
                logit_eps=cfg.logit_eps,
                nu_cp=cfg.nu_cp,
                delta_cp=cfg.delta_cp,
            )
        probs_all = fit.params.predict(f) if fit.ok and fit.params is not None else None
    diag["calib_fit_s"] = time.perf_counter() - t1
    diag["n_folds"] = n_folds
    diag["calibration"] = fit.diagnostics

    if not fit.ok or probs_all is None:
        return CascadeResult(
            final_labels=y_hat,
            calib_indices=a_idx,
            routed_indices=np.zeros(0, dtype=np.int64),
            probabilities=None,
            status="calibration_failed",
            diagnostics=diag,
        )

    t2 = time.perf_counter()
    order_axis = f[unverified] if cfg.calibrator != "gam" else probs_all[unverified]
    plan = select_routing_set(
        unverified,
        probs_all[unverified],
        order_axis,
        y_ref[unverified],
        n_known_pos=int(known_y[known_mask].sum()),
        n_known_total=int(known_mask.sum()),
        n_total=n,
        alpha=cfg.alpha,
    )
    d_idx = plan.verify_indices
    if d_idx.size > 0:
        d_y = np.asarray(label_ids(d_idx.tolist(), "D"), dtype=np.int32).reshape(-1)
        y_hat[d_idx] = d_y == 1
    diag["route_s"] = time.perf_counter() - t2
    diag["n_D"] = int(d_idx.size)
    diag["r_plus"] = plan.r_plus
    diag["r_minus"] = plan.r_minus
    diag["estimated_f1"] = plan.estimated_f1

    return CascadeResult(
        final_labels=y_hat,
        calib_indices=a_idx,
        routed_indices=d_idx,
        probabilities=probs_all,
        status="routed",
        diagnostics=diag,
    )
