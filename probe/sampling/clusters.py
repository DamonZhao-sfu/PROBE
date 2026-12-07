from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Interval = tuple[int, int]


def fit_clusters(
    w: np.ndarray, mu: float = 1.5, max_clusters: int = 6
) -> list[Interval]:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    pos = np.flatnonzero(w != 0.0)
    k_max = int(max_clusters)
    if pos.size == 0 or k_max <= 0:
        return []
    eps_k, eps_len = 1e-3, 1e-9
    y = (w[pos] > 0.0).astype(np.float64)
    cost_in = (1.0 - y) + eps_len
    cost_out = y
    mu_eff = float(mu) + eps_k
    m = pos.size
    inf = 1e18
    out_dp = np.full(k_max + 1, inf)
    in_dp = np.full(k_max + 1, inf)
    out_dp[0] = 0.0
    entered = np.zeros((m, k_max + 1), dtype=bool)
    left_in = np.zeros((m, k_max + 1), dtype=bool)
    for i in range(m):
        start_new = np.full(k_max + 1, inf)
        start_new[1:] = out_dp[:-1] + mu_eff
        enter = start_new < in_dp
        new_in = np.where(enter, start_new, in_dp) + cost_in[i]
        leave = in_dp < out_dp
        new_out = np.where(leave, in_dp, out_dp) + cost_out[i]
        entered[i] = enter
        left_in[i] = leave
        out_dp, in_dp = new_out, new_in
    best_out = int(np.argmin(out_dp))
    best_in = int(np.argmin(in_dp))
    state_in = bool(in_dp[best_in] < out_dp[best_out])
    q = best_in if state_in else best_out
    clusters: list[Interval] = []
    right: int | None = None
    for i in range(m - 1, -1, -1):
        if state_in:
            if right is None:
                right = i
            if entered[i, q]:
                clusters.append((int(pos[i]), int(pos[right])))
                right, state_in, q = None, False, q - 1
        else:
            state_in = bool(left_in[i, q])
    clusters.reverse()
    return clusters


def find_seeds(w: np.ndarray, clusters: Sequence[Interval]) -> list[int]:
    inside = np.zeros(len(w), dtype=bool)
    for a, b in clusters:
        inside[a : b + 1] = True
    return [int(r) for r in np.flatnonzero((np.asarray(w) > 0.0) & ~inside)]


def _gaps(
    w: np.ndarray, clusters: Sequence[Interval], seeds: Sequence[int]
) -> list[tuple[int, int, str]]:
    w = np.asarray(w)
    n = w.size
    labeled = np.flatnonzero(w != 0.0)
    if labeled.size == 0:
        return [(0, n - 1, "cluster")] if n else []
    out: list[tuple[int, int, str]] = []
    if labeled[0] > 0:
        out.append((0, int(labeled[0]) - 1, "cluster"))
    for kind, items in (("cluster", list(clusters)), ("seed", [(s, s) for s in seeds])):
        for a, b in items:
            ia = int(np.searchsorted(labeled, a))
            ib = int(np.searchsorted(labeled, b))
            prev_row = int(labeled[ia - 1]) if ia > 0 else -1
            next_row = int(labeled[ib + 1]) if ib + 1 < labeled.size else n
            if a - prev_row > 1:
                out.append((prev_row + 1, a - 1, kind))
            if next_row - b > 1:
                out.append((b + 1, next_row - 1, kind))
    return out


def build_windows(
    w: np.ndarray,
    clusters: Sequence[Interval],
    seeds: Sequence[int],
    prev_windows: Sequence[Interval],
    exploit_round: int,
    rho: float,
) -> tuple[list[Interval], list[float]]:
    n = int(np.asarray(w).size)
    sched = max(1.0, n / (rho ** max(0, exploit_round - 1)))
    raw: list[tuple[int, int, bool]] = []
    for lo, hi, kind in _gaps(w, clusters, seeds):
        center2 = lo + hi
        w_prev = sched
        for a, b in prev_windows:
            if 2 * a <= center2 <= 2 * b:
                w_prev = float(b - a + 1)
                break
        width = int(min(n, max(hi - lo + 1, math.ceil(w_prev / rho - 1e-9), 1)))
        start = max(0, min((center2 + 1 - width) // 2, n - width))
        raw.append((start, start + width - 1, kind == "cluster"))
    raw.extend((a, b, True) for a, b in clusters)
    raw.sort()
    merged: list[list] = []
    for a, b, is_cluster in raw:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = merged[-1][2] or is_cluster
        else:
            merged.append([a, b, is_cluster])
    n_seed_only = sum(1 for entry in merged if not entry[2])
    windows = [(int(a), int(b)) for a, b, _ in merged]
    weights = [1.0 if is_cluster else 1.0 / n_seed_only for _, _, is_cluster in merged]
    return windows, weights


def sample_in_windows(
    windows: Sequence[Interval],
    weights: Sequence[float],
    labeled_mask: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = labeled_mask.size
    if count <= 0 or n == 0:
        return np.zeros(0, dtype=np.int64)
    in_window = np.zeros(n, dtype=bool)
    for a, b in windows:
        in_window[a : b + 1] = True
    free = ~labeled_mask
    outside = np.flatnonzero(free & ~in_window)
    cands = [np.flatnonzero(free[a : b + 1]) + a for a, b in windows]
    wts = np.asarray(weights, dtype=np.float64)
    room = int(sum(c.size for c in cands))
    n_window = int(min(room, count))
    n_outside = int(min(outside.size, count - n_window))

    share = np.zeros(len(cands), dtype=np.int64)
    left = n_window
    while left > 0:
        active = [i for i in range(len(cands)) if share[i] < cands[i].size]
        if not active:
            break
        tot = float(wts[active].sum())
        gave = 0
        for i in sorted(active, key=lambda idx: -wts[idx]):
            give = int(
                min(
                    max(1, math.floor(left * wts[i] / tot)),
                    cands[i].size - share[i],
                    left - gave,
                )
            )
            share[i] += give
            gave += give
            if gave >= left:
                break
        left -= gave

    picks: list[np.ndarray] = []
    for i, k in enumerate(share.tolist()):
        if k > 0:
            picks.append(rng.choice(cands[i], size=k, replace=False))
    if n_outside > 0:
        picks.append(rng.choice(outside, size=n_outside, replace=False))
    return (
        np.concatenate(picks).astype(np.int64) if picks else np.zeros(0, dtype=np.int64)
    )
