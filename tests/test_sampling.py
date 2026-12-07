from __future__ import annotations

import itertools

import numpy as np
import pytest

from probe.config import SamplingConfig
from probe.sampling.baselines import (
    sample_stratified_neyman,
    sample_top_k,
    sample_uniform,
    sample_uqe_active,
)
from probe.sampling.clusters import build_windows, find_seeds, fit_clusters
from probe.sampling.sas import one_sided_lower, selectivity_adaptive_sample
from probe.sampling.strata import geometric_strata


def _brute_force_clusters(y_labeled: list[int], mu: float, i_max: int) -> float:
    m = len(y_labeled)
    best = float("inf")
    for bits in itertools.product((0, 1), repeat=m):
        clusters = 0
        for i, b in enumerate(bits):
            if b == 1 and (i == 0 or bits[i - 1] == 0):
                clusters += 1
        if clusters > i_max:
            continue
        loss = sum(
            (1 - y_labeled[i]) if bits[i] == 1 else y_labeled[i] for i in range(m)
        ) + mu * clusters
        best = min(best, loss)
    return best


def test_fit_clusters_matches_exact_objective():
    y = [1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1]
    w = np.array([2 * v - 1 for v in y], dtype=np.float64)
    clusters = fit_clusters(w, mu=1.5, max_clusters=6)
    inside = np.zeros(len(y), dtype=bool)
    for a, b in clusters:
        inside[a : b + 1] = True
    obj = (
        sum(1 for i, v in enumerate(y) if v == 1 and not inside[i])
        + sum(1 for i, v in enumerate(y) if v == 0 and inside[i])
        + 1.5 * len(clusters)
    )
    assert obj == pytest.approx(_brute_force_clusters(y, 1.5, 6), abs=1e-9)
    seeds = find_seeds(w, clusters)
    assert all(y[s] == 1 and not inside[s] for s in seeds)


def test_one_sided_lower_gate():
    assert one_sided_lower(1000, 100, 0, 0.05) == 0
    k_lo = one_sided_lower(1000, 100, 15, 0.05)
    assert k_lo / 1000.0 > 0.05
    k_rare = one_sided_lower(1000, 100, 2, 0.05)
    assert k_rare / 1000.0 < 0.05


def test_geometric_strata_partition():
    order = np.arange(1000, dtype=np.int64)
    strata = geometric_strata(order, max_strata=10)
    assert len(strata) == 10
    combined = np.concatenate(strata)
    np.testing.assert_array_equal(combined, order)
    sizes = [len(s) for s in strata]
    assert sizes[-1] > sizes[0]


@pytest.mark.parametrize("n,expected", [(99, 1), (266, 2), (25440, 254)])
def test_sas_default_batch_size(n: int, expected: int):
    batches: list[int] = []

    def oracle(ids):
        batches.append(len(ids))
        return np.zeros(len(ids), dtype=np.int32)

    selectivity_adaptive_sample(
        -np.arange(n, dtype=np.float64),
        oracle,
        min(500, n),
        SamplingConfig(f_pilot=0.0, seed=0),
    )
    assert max(batches) == expected


def test_sas_discovers_multi_cluster_and_switches_branches():
    n = 400
    scores = np.linspace(5.0, -5.0, n)
    rare_truth = np.zeros(n, dtype=np.int32)
    rare_truth[[1, 2, 3, 120, 121, 122]] = 1
    res_rare = selectivity_adaptive_sample(
        scores, lambda ids: rare_truth[ids], 60, SamplingConfig(seed=0)
    )
    assert res_rare.pilot.branch == "multi"
    assert res_rare.labeled_indices.size == 60
    assert int(res_rare.labeled_values.sum()) >= 3

    dense_truth = (np.arange(n) % 4 == 0).astype(np.int32)
    res_dense = selectivity_adaptive_sample(
        scores, lambda ids: dense_truth[ids], 100, SamplingConfig(seed=0)
    )
    assert res_dense.pilot.branch == "stratified"
    assert res_dense.labeled_indices.size == 100


def test_windows_merge_and_weights():
    w = np.zeros(50, dtype=np.float64)
    w[[2, 3, 25]] = 1.0
    w[[10, 40]] = -1.0
    clusters = fit_clusters(w, mu=1.5, max_clusters=6)
    seeds = find_seeds(w, clusters)
    windows, weights = build_windows(w, clusters, seeds, [], exploit_round=1, rho=2.0)
    assert len(windows) == len(weights)
    assert all(0 <= a <= b < 50 for a, b in windows)


def test_sampling_baselines_respect_budget():
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=(n, 6))
    scores = x[:, 0]
    y = (scores > 1.0).astype(np.int32)
    oracle = lambda ids: y[ids]

    for ids, vals in (
        sample_uniform(n, oracle, 20, seed=0),
        sample_top_k(scores, oracle, 20),
        sample_stratified_neyman(scores, oracle, 20, seed=0),
        sample_uqe_active(x, oracle, 20, batch_size=8, seed=0),
    ):
        assert ids.size == 20 and vals.size == 20
        assert len(set(ids.tolist())) == 20
