from __future__ import annotations

import numpy as np


def geometric_strata(order: np.ndarray, max_strata: int = 10) -> list[np.ndarray]:
    order = np.asarray(order, dtype=np.int64).reshape(-1)
    n = order.size
    if n == 0:
        return []
    h = int(max(1, min(int(max_strata), int(np.floor(np.log2(n))) + 1)))
    w0 = n / (2.0**h - 1.0)
    bounds = [int(np.ceil(w0 * (2.0**k - 1.0))) for k in range(h + 1)]
    bounds[-1] = n
    return [order[a:b] for a, b in zip(bounds, bounds[1:]) if b > a]


def neyman_batch_allocation(
    free_counts: np.ndarray,
    weights: np.ndarray,
    batch_size: int,
    start: int = 0,
) -> np.ndarray:
    counts = np.asarray(free_counts, dtype=np.int64)
    wts_all = np.asarray(weights, dtype=np.float64)
    take = np.zeros(len(counts), dtype=np.int64)
    if len(counts) == 0 or batch_size <= 0:
        return take
    live = [h for h in np.roll(np.arange(len(counts)), -start) if counts[h] > 0]
    for h in live[:batch_size]:
        take[h] = 1
    left = int(batch_size) - int(take.sum())
    while left > 0:
        room = counts - take
        active = np.flatnonzero(room > 0)
        if active.size == 0:
            break
        wts = wts_all[active]
        if wts.sum() <= 0.0:
            wts = counts[active].astype(np.float64)
        raw = wts / wts.sum() * left
        give = np.minimum(np.floor(raw).astype(np.int64), room[active])
        rem = left - int(give.sum())
        for idx in np.argsort(-(raw - np.floor(raw)), kind="stable")[:rem]:
            if give[idx] < room[active][idx]:
                give[idx] += 1
        if give.sum() == 0:
            give[int(np.argmax(room[active]))] = 1
        take[active] += give
        left -= int(give.sum())
    return take
