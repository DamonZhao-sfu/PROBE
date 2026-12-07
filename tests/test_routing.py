from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from probe.config import CalibrationConfig
from probe.routing.calibration_sample import draw_calibration_sample
from probe.routing.cascade import run_calibrated_cascade
from probe.routing.gam import fit_gam
from probe.routing.platt import (
    clipped_logit,
    compute_oof_scores,
    fit_platt,
    stable_bce,
    stratified_cp_upper,
)
from probe.routing.router import best_splits, expected_counts, select_routing_set


def test_calibration_sample_merges_to_ceil_eps_m():
    pool = np.arange(100, dtype=np.int64)
    scores = np.linspace(0.0, 1.0, 100)
    rng = np.random.default_rng(0)

    sample = draw_calibration_sample(pool, scores, 10, n_bin=10, eps_a=0.2, rng=rng)
    assert sample.stratum_sizes.size <= math.ceil(0.2 * 10)
    assert sample.indices.size == 10
    assert np.all(sample.sample_counts >= 1)
    assert sample.weights.sum() == pytest.approx(100.0)


def test_platt_matches_exact_eq5_hard_labels_and_eq6_anchor():
    fa = np.array([0.05, 0.25, 0.50, 0.78, 0.92])
    ya = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    w = np.array([4.0, 3.0, 1.0, 2.0, 1.0])
    sa = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    fl = np.array([0.12, 0.40, 0.73, 0.95])
    yl = np.array([0.0, 1.0, 1.0, 1.0])

    xa = clipped_logit(fa, 1e-6)
    xl = clipped_logit(fl, 1e-6)

    def ref_loss(theta):
        a, c, cl = theta
        return float(
            np.dot(w / w.mean(), stable_bce(a * xa + c, ya))
            + np.sum(stable_bce(a * xl + cl, yl))
        )

    ref = minimize(
        ref_loss,
        [1.0, 0.0, 0.0],
        bounds=[(0.0, None), (None, None), (None, None)],
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    fit = fit_platt(fa, ya, w, sa, fl, yl, logit_eps=1e-6, nu_cp=0.15, delta_cp=0.05)
    assert fit.ok and fit.params is not None
    np.testing.assert_allclose(
        [fit.params.a, fit.params.c, fit.params.c_l], ref.x, atol=1e-4
    )
    p = fit.params.predict(fa)
    assert abs(float(np.dot(w, p)) - float(np.dot(w, ya))) < 1e-8


def test_zero_positive_a_uses_cp_upper_bound():
    fa = np.linspace(0.05, 0.90, 6)
    ya = np.zeros(6)
    wa = np.full(6, 10.0)
    sa = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    fl = np.array([0.05, 0.2, 0.4, 0.7, 0.95])
    yl = np.array([0.0, 0.0, 1.0, 1.0, 1.0])

    fit = fit_platt(fa, ya, wa, sa, fl, yl, nu_cp=0.15, delta_cp=0.05)
    assert fit.ok and fit.diagnostics["cp_used"] is True
    expected_target = 0.15 * stratified_cp_upper(ya, wa, sa, delta_cp=0.05)
    assert abs(float(np.dot(wa, fit.params.predict(fa))) - expected_target) < 1e-8


def test_dinkelbach_matches_bruteforce():
    rng = np.random.default_rng(42)
    n = 30
    p = rng.uniform(0.02, 0.98, size=n)
    y_ref = p >= 0.5
    counts = expected_counts(p, y_ref, n_known_pos=3)
    pos_err = np.sort(1.0 - p[y_ref])[::-1]
    neg_err = np.sort(p[~y_ref])[::-1]

    k_fast, f_fast = best_splits(pos_err, neg_err, counts, n)
    sp = np.concatenate([[0.0], np.cumsum(pos_err)])
    sm = np.concatenate([[0.0], np.cumsum(neg_err)])
    for r in range(n + 1):
        best_f = -1.0
        for kp in range(max(0, r - neg_err.size), min(r, pos_err.size) + 1):
            km = r - kp
            tp = counts.tp + sm[km]
            den = 2.0 * tp + max(counts.fp - sp[kp], 0.0) + max(counts.fn - sm[km], 0.0)
            best_f = max(best_f, 2.0 * tp / den)
        assert f_fast[r] == pytest.approx(best_f, abs=1e-12)


def test_calibration_failure_keeps_refined_predictions():
    n = 60
    f = np.linspace(0.05, 0.95, n)
    y_ref = f >= 0.5
    l_idx = np.arange(8, dtype=np.int64)
    l_y = (l_idx % 2).astype(np.int32)

    res = run_calibrated_cascade(
        refined_scores=f,
        refined_labels=y_ref,
        labeled_indices=l_idx,
        labeled_values=l_y,
        refine_fn=lambda tr_idx, tr_y: f,
        label_ids=lambda ids, stage: np.ones(len(ids), dtype=np.int32),
        budget_a=6,
        config=CalibrationConfig(alpha=0.5, seed=0),
    )
    assert res.status == "calibration_failed"
    assert res.routed_indices.size == 0
    unverified = np.setdiff1d(np.arange(n), np.r_[l_idx, res.calib_indices])
    np.testing.assert_array_equal(res.final_labels[unverified], y_ref[unverified])
    np.testing.assert_array_equal(res.final_labels[l_idx], l_y == 1)


def test_gam_calibrator_and_oof_folds():
    l_idx = np.arange(10, dtype=np.int64)
    l_y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    oof, n_folds = compute_oof_scores(
        lambda tr, ty: np.linspace(0.1, 0.9, 20), l_idx, l_y, r_fold_max=5, seed=0
    )
    assert n_folds == 3 and oof is not None and oof.size == 10

    fa = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    ya = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    wa = np.full(6, 5.0)
    sa = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    fit = fit_gam(fa, ya, wa, sa, oof, l_y)
    assert fit.ok and fit.params is not None
    probs = fit.params.predict(fa)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_routing_alpha_endpoints():
    ids = np.arange(10, dtype=np.int64)
    p = np.linspace(0.1, 0.9, 10)
    y_ref = p >= 0.5
    p0 = select_routing_set(
        ids, p, p, y_ref, n_known_pos=2, n_known_total=10, n_total=20, alpha=0.0
    )
    p1 = select_routing_set(
        ids, p, p, y_ref, n_known_pos=2, n_known_total=10, n_total=20, alpha=1.0
    )
    assert p0.verify_indices.size == 0
    assert p1.verify_indices.size == 10
