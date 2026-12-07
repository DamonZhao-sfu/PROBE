from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationSample:
    indices: np.ndarray
    weights: np.ndarray
    stratum_ids: np.ndarray
    stratum_sizes: np.ndarray
    sample_counts: np.ndarray


def build_score_strata(
    pool_idx: np.ndarray,
    scores: np.ndarray,
    n_bin: int = 10,
    max_strata: int = 10,
) -> list[np.ndarray]:
    if n_bin < 1 or max_strata < 1:
        raise ValueError("n_bin and max_strata must be positive")
    pool = np.asarray(pool_idx, dtype=np.int64).reshape(-1)
    if pool.size == 0:
        return []
    pool_scores = np.asarray(scores, dtype=np.float64)[pool]
    if not np.isfinite(pool_scores).all():
        raise ValueError("scores must be finite")
    clipped = np.clip(pool_scores, 0.0, 1.0)
    bin_id = np.minimum((clipped * n_bin).astype(np.int64), n_bin - 1)
    strata = [pool[bin_id == b] for b in range(n_bin) if np.any(bin_id == b)]
    while len(strata) > max_strata:
        pair_sizes = [
            strata[j].size + strata[j + 1].size for j in range(len(strata) - 1)
        ]
        j = int(np.argmin(pair_sizes))
        strata = (
            strata[:j] + [np.concatenate([strata[j], strata[j + 1]])] + strata[j + 2 :]
        )
    return strata


def _add_fewest_draws(
    sizes: np.ndarray, counts: np.ndarray, draws: int
) -> np.ndarray:
    new_counts = counts.copy()
    for _ in range(int(draws)):
        open_strata = np.flatnonzero(new_counts < sizes)
        if open_strata.size == 0:
            break
        j = open_strata[int(np.argmin(new_counts[open_strata]))]
        new_counts[j] += 1
    return new_counts


def allocate_neyman_with_floor(
    sizes: np.ndarray,
    mean_scores: np.ndarray,
    m: int,
    *,
    eps_a: float = 0.2,
) -> np.ndarray:
    sizes = np.asarray(sizes, dtype=np.int64).reshape(-1)
    f_bar = np.clip(np.asarray(mean_scores, dtype=np.float64).reshape(-1), 0.0, 1.0)
    counts = np.zeros(sizes.size, dtype=np.int64)
    m = min(max(0, int(m)), int(sizes.sum()))
    if m == 0 or sizes.size == 0:
        return counts

    n_even = min(m, max(sizes.size, int(math.ceil(eps_a * m))))
    counts = _add_fewest_draws(sizes, counts, n_even)
    left = m - int(counts.sum())
    if left <= 0:
        return counts

    room = sizes - counts
    eta = sizes.astype(np.float64) * np.sqrt(f_bar * (1.0 - f_bar))
    eta = np.where(room > 0, eta, 0.0)
    if eta.sum() <= 0.0:
        return _add_fewest_draws(sizes, counts, left)

    want = np.minimum(np.floor(left * eta / eta.sum()).astype(np.int64), room)
    counts = counts + want
    spare = m - int(counts.sum())
    if spare > 0:
        counts = _add_fewest_draws(sizes, counts, spare)
    return counts


def draw_calibration_sample(
    pool_idx: np.ndarray,
    refined_scores: np.ndarray,
    budget_a: int,
    *,
    n_bin: int = 10,
    eps_a: float = 0.2,
    rng: np.random.Generator,
) -> CalibrationSample:
    pool = np.asarray(pool_idx, dtype=np.int64).reshape(-1)
    m = min(max(0, int(budget_a)), int(pool.size))
    if m == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return CalibrationSample(empty_i, empty_f, empty_i, empty_i, empty_i)

    max_strata = max(1, min(m, int(math.ceil(eps_a * m))))
    strata = build_score_strata(pool, refined_scores, n_bin=n_bin, max_strata=max_strata)
    scores = np.asarray(refined_scores, dtype=np.float64)
    sizes = np.array([s.size for s in strata], dtype=np.int64)
    mean_scores = np.array(
        [float(np.clip(scores[s].mean(), 0.0, 1.0)) for s in strata], dtype=np.float64
    )
    quotas = allocate_neyman_with_floor(sizes, mean_scores, m, eps_a=eps_a)

    chosen_list: list[np.ndarray] = []
    weight_list: list[np.ndarray] = []
    stratum_id_list: list[np.ndarray] = []
    for j, (st, nj) in enumerate(zip(strata, quotas.tolist())):
        if nj <= 0:
            continue
        drawn = np.sort(rng.choice(st, size=nj, replace=False).astype(np.int64))
        chosen_list.append(drawn)
        weight_list.append(np.full(nj, st.size / nj, dtype=np.float64))
        stratum_id_list.append(np.full(nj, j, dtype=np.int64))

    return CalibrationSample(
        indices=np.concatenate(chosen_list),
        weights=np.concatenate(weight_list),
        stratum_ids=np.concatenate(stratum_id_list),
        stratum_sizes=sizes,
        sample_counts=quotas,
    )
