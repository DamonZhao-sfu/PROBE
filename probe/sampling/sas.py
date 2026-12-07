from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from math import ceil

import numpy as np
from scipy.stats import hypergeom

from probe.config import SamplingConfig
from probe.sampling.clusters import (
    build_windows,
    find_seeds,
    fit_clusters,
    sample_in_windows,
)
from probe.sampling.strata import geometric_strata, neyman_batch_allocation


@dataclass
class PilotState:
    budget: int
    sampled_ids: list[int] = field(default_factory=list)
    positives: list[int] = field(default_factory=list)
    pi_low: float = 0.0
    branch: str = "multi"


@dataclass
class SamplingResult:
    order: np.ndarray
    labeled_indices: np.ndarray
    labeled_values: np.ndarray
    pilot: PilotState
    trace: list[dict]


def one_sided_lower(n_total: int, n_sample: int, n_pos: int, delta: float = 0.05) -> int:
    if not (0 <= n_pos <= n_sample <= n_total and 0.0 < delta < 1.0):
        raise ValueError("invalid finite-population observation")
    if n_sample == 0 or n_pos == 0:
        return 0
    lo, hi = n_pos, n_total - n_sample + n_pos
    while lo < hi:
        mid = (lo + hi) // 2
        if hypergeom.sf(n_pos - 1, n_total, mid, n_sample) > delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def selectivity_adaptive_sample(
    scores: np.ndarray,
    label_ids: Callable[[Sequence[int]], np.ndarray],
    budget_l: int,
    config: SamplingConfig | None = None,
) -> SamplingResult:
    cfg = config or SamplingConfig()
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    n = scores.size
    if budget_l < 0 or int(budget_l) != budget_l:
        raise ValueError("budget_l must be a nonnegative integer")
    b0 = (
        cfg.batch_size
        if cfg.batch_size is not None
        else max(1, int(np.floor(cfg.batch_fraction * n)))
    )
    cfg = replace(cfg, batch_size=b0)

    order = np.argsort(-scores, kind="stable").astype(np.int64)
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[order] = np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(cfg.seed)
    pilot_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1]))
    pilot_order = pilot_rng.permutation(n)

    cap = min(int(budget_l), n)
    labeled = np.zeros(n, dtype=bool)
    w = np.zeros(n, dtype=np.float64)
    labels_by_id: dict[int, int] = {}
    trace: list[dict] = []

    def acquire(ranks: Sequence[int], stage: str) -> None:
        chosen_ranks = []
        for r in ranks:
            r_int = int(r)
            if labeled[r_int] or len(labels_by_id) >= cap:
                continue
            labeled[r_int] = True
            chosen_ranks.append(r_int)
        if not chosen_ranks:
            return
        ids = [int(order[r]) for r in chosen_ranks]
        vals = np.asarray(label_ids(ids), dtype=np.int32).reshape(-1)
        if vals.size != len(ids):
            raise ValueError("oracle returned mismatched label count")
        for r_int, cid, y in zip(chosen_ranks, ids, vals.tolist()):
            labels_by_id[cid] = int(y)
            w[r_int] = 2.0 * int(y) - 1.0
        trace.append(
            {
                "stage": stage,
                "ids": ids,
                "labeled_count": len(labels_by_id),
                "positive_count": int((w > 0.0).sum()),
            }
        )

    m0 = min(cap, int(np.floor(cfg.f_pilot * budget_l)))
    pilot_ranks = [int(r) for r in pilot_order[:m0]]
    acquire(pilot_ranks, "pilot")
    pilot_ids = [int(order[r]) for r in pilot_ranks if int(order[r]) in labels_by_id]
    n0 = len(pilot_ids)
    k0 = sum(labels_by_id[cid] for cid in pilot_ids)
    pi_low = one_sided_lower(n, n0, k0, cfg.delta_sel) / n if n > 0 else 0.0

    if cfg.policy == "gated":
        branch = "stratified" if pi_low > cfg.p_star else "multi"
    else:
        branch = cfg.policy

    pilot = PilotState(
        budget=m0,
        sampled_ids=pilot_ids,
        positives=[cid for cid in pilot_ids if labels_by_id[cid] == 1],
        pi_low=pi_low,
        branch=branch,
    )
    trace.append({"stage": "gate", "n0": n0, "k0": k0, "pi_low": pi_low, "branch": branch})

    if branch == "stratified":
        strata = geometric_strata(np.arange(n, dtype=np.int64), cfg.m_train)
        queues = [deque(rng.permutation(s).tolist()) for s in strata]
        stratum_of = np.empty(n, dtype=np.int64)
        for h, s in enumerate(strata):
            stratum_of[s] = h
        pos = np.zeros(len(strata), dtype=np.float64)
        cnt = np.zeros(len(strata), dtype=np.float64)
        for r_int in pilot_ranks:
            cid = int(order[r_int])
            if cid in labels_by_id:
                h = int(stratum_of[r_int])
                cnt[h] += 1.0
                pos[h] += labels_by_id[cid]
        pi_hat = np.divide(pos, cnt, out=np.zeros_like(pos), where=cnt > 0.0)
        eta = np.array(
            [len(s) * np.sqrt(p * (1.0 - p)) for s, p in zip(strata, pi_hat)],
            dtype=np.float64,
        )
        batch_no = 0
        while len(labels_by_id) < cap and (~labeled).any():
            queues = [deque(r_int for r_int in q if not labeled[r_int]) for q in queues]
            b = min(b0, cap - len(labels_by_id), int((~labeled).sum()))
            take = neyman_batch_allocation(
                np.array([len(q) for q in queues], dtype=np.int64),
                eta,
                b,
                batch_no % max(1, len(queues)),
            )
            ranks = [
                queues[h].popleft()
                for h in range(len(queues))
                for _ in range(int(take[h]))
            ]
            acquire(ranks, "stratified")
            batch_no += 1
    else:
        seed_queue: deque[int] = deque()
        windows: list[tuple[int, int]] = []
        exploit_round = 0
        lam_explore = 0.0
        rho: float | None = None
        while len(labels_by_id) < cap and (~labeled).any():
            b = min(b0, cap - len(labels_by_id), int((~labeled).sum()))
            mask = labeled.copy()
            ranks: list[int] = []

            lam_explore += cfg.eps_explore * b
            n_explore = min(b, int(lam_explore), int((~mask).sum()))
            lam_explore -= n_explore
            if n_explore > 0:
                chosen = rng.choice(
                    np.flatnonzero(~mask), size=n_explore, replace=False
                )
                ranks.extend(chosen.tolist())
                mask[chosen] = True

            rest = b - len(ranks)
            if int((w > 0.0).sum()) < cfg.n_min:
                top = np.flatnonzero(~mask)[:rest]
                ranks.extend(top.tolist())
                trace.append({"stage": "explore", "n_top": int(top.size)})
            else:
                exploit_round += 1
                if rho is None:
                    n_batches = max(1, ceil((cap - len(labels_by_id)) / b0))
                    rho = max(1.0, float(n)) ** (1.0 / n_batches)
                clusters = fit_clusters(w, cfg.mu, cfg.i_max)
                seeds = find_seeds(w, clusters)
                active_ids = {int(order[s]) for s in seeds}
                seed_queue = deque(cid for cid in seed_queue if cid in active_ids)
                queued = set(seed_queue)
                for s in seeds:
                    cid = int(order[s])
                    if cid not in queued:
                        seed_queue.append(cid)
                        queued.add(cid)

                windows, weights = build_windows(
                    w, clusters, seeds, windows, exploit_round, rho
                )
                n_seed = rest // 2 if seed_queue else 0
                for _ in range(n_seed):
                    if not seed_queue or not (~mask).any():
                        break
                    cid = seed_queue.popleft()
                    seed_queue.append(cid)
                    free = np.flatnonzero(~mask)
                    nearest = int(free[np.argmin(np.abs(free - rank_of[cid]))])
                    ranks.append(nearest)
                    mask[nearest] = True

                selected = sample_in_windows(
                    windows, weights, mask, b - len(ranks), rng
                )
                ranks.extend(selected.tolist())
                trace.append(
                    {
                        "stage": "exploit",
                        "clusters": clusters,
                        "seeds": seeds,
                        "windows": windows,
                        "rho": rho,
                    }
                )
            acquire(ranks, "multi")

    labeled_indices = np.array(list(labels_by_id.keys()), dtype=np.int64)
    labeled_values = np.array(list(labels_by_id.values()), dtype=np.int32)
    return SamplingResult(
        order=order,
        labeled_indices=labeled_indices,
        labeled_values=labeled_values,
        pilot=pilot,
        trace=trace,
    )
