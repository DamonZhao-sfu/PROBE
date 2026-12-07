from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExpectedCounts:
    tp: float
    fp: float
    fn: float

    def f1(self) -> float:
        den = 2.0 * self.tp + self.fp + self.fn
        return float("nan") if den <= 0.0 else 2.0 * self.tp / den


@dataclass(frozen=True)
class RoutingPlan:
    verify_indices: np.ndarray
    r_plus: int
    r_minus: int
    estimated_f1: float
    objective_value: float


def expected_counts(
    p: np.ndarray, y_refined: np.ndarray, n_known_pos: int
) -> ExpectedCounts:
    probs = np.asarray(p, dtype=np.float64)
    pos = np.asarray(y_refined, dtype=bool)
    return ExpectedCounts(
        tp=float(n_known_pos) + float(probs[pos].sum()),
        fp=float((1.0 - probs[pos]).sum()),
        fn=float(probs[~pos].sum()),
    )


def best_splits(
    a: np.ndarray,
    b: np.ndarray,
    counts: ExpectedCounts,
    r_max: int,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sp = np.concatenate([[0.0], np.cumsum(a)])
    sm = np.concatenate([[0.0], np.cumsum(b)])
    r = np.arange(int(r_max) + 1)
    lo = np.maximum(0, r - b.size)
    hi = np.minimum(r, a.size)

    def f1_of(k: np.ndarray) -> np.ndarray:
        tp = counts.tp + sm[r - k]
        den = (
            2.0 * tp
            + np.maximum(counts.fp - sp[k], 0.0)
            + np.maximum(counts.fn - sm[r - k], 0.0)
        )
        out = np.full(k.shape, np.nan, dtype=np.float64)
        np.divide(2.0 * tp, den, out=out, where=den > 0.0)
        return out

    def argmax_phi(lam: np.ndarray) -> np.ndarray:
        left, right = lo.copy(), hi.copy()
        while True:
            active = left < right
            if not active.any():
                return left
            mid = (left + right) // 2
            m = np.where(active, mid, lo)
            nb = np.clip(r - m - 1, 0, max(b.size - 1, 0))
            ga = (
                a[np.clip(m, 0, max(a.size - 1, 0))]
                if a.size
                else np.zeros_like(lam)
            )
            gb = b[nb] if b.size else np.zeros_like(lam)
            stop = lam * ga - (2.0 - lam) * gb <= 0.0
            right = np.where(active & stop, mid, right)
            left = np.where(active & ~stop, mid + 1, left)

    k = lo.copy()
    f = f1_of(k)
    lam = np.where(np.isfinite(f), f, 0.0)
    for _ in range(max_iter):
        k_new = argmax_phi(lam)
        f_new = f1_of(k_new)
        better = np.isfinite(f_new) & (f_new > lam + 1e-15)
        if not better.any():
            break
        k = np.where(better, k_new, k)
        lam = np.where(better, f_new, lam)
        f = np.where(better, f_new, f)

    k_min = argmax_phi(lam)
    f_min = f1_of(k_min)
    use = np.isfinite(f_min) & (f_min >= f - 1e-15) & (k_min <= k)
    k = np.where(use, k_min, k)
    f = np.where(use, f_min, f)
    return k.astype(np.int64), f


def select_routing_set(
    unverified_ids: np.ndarray,
    p: np.ndarray,
    scores: np.ndarray,
    y_refined: np.ndarray,
    *,
    n_known_pos: int,
    n_known_total: int,
    n_total: int,
    alpha: float = 0.5,
) -> RoutingPlan:
    ids = np.asarray(unverified_ids, dtype=np.int64).reshape(-1)
    probs = np.asarray(p, dtype=np.float64).reshape(-1)
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = np.asarray(y_refined, dtype=bool).reshape(-1)
    r_max = int(ids.size)
    if r_max == 0:
        return RoutingPlan(np.zeros(0, dtype=np.int64), 0, 0, float("nan"), 0.0)

    pos_order = np.lexsort((ids[pos], sc[pos]))
    neg_order = np.lexsort((ids[~pos], -sc[~pos]))
    pos_rows = ids[pos][pos_order]
    neg_rows = ids[~pos][neg_order]

    counts = expected_counts(probs, pos, n_known_pos)
    r_plus_all, f_all = best_splits(
        1.0 - probs[pos][pos_order], probs[~pos][neg_order], counts, r_max
    )

    alpha_c = float(min(max(alpha, 0.0), 1.0))
    if alpha_c >= 1.0:
        r_best = r_max
        r_plus = int(r_plus_all[r_best])
        f_best = float(f_all[r_best])
        obj_best = 1.0 - f_best if np.isfinite(f_best) else float("nan")
    elif alpha_c <= 0.0:
        r_best = 0
        r_plus = 0
        f_best = float(f_all[0])
        obj_best = float(n_known_total) / float(max(1, n_total))
    else:
        r_vals = np.arange(r_max + 1, dtype=np.float64)
        delegation = (float(n_known_total) + r_vals) / float(max(1, n_total))
        objectives = alpha_c * (1.0 - f_all) + (1.0 - alpha_c) * delegation
        valid = np.isfinite(objectives)
        if valid.any():
            masked = np.where(valid, objectives, np.inf)
            r_best = int(np.argmin(masked))
            r_plus = int(r_plus_all[r_best])
            f_best = float(f_all[r_best])
            obj_best = float(objectives[r_best])
        else:
            r_best, r_plus, f_best, obj_best = 0, 0, float("nan"), float("nan")

    r_minus = r_best - r_plus
    verify = np.sort(np.concatenate([pos_rows[:r_plus], neg_rows[:r_minus]]))
    return RoutingPlan(
        verify_indices=verify,
        r_plus=r_plus,
        r_minus=r_minus,
        estimated_f1=f_best,
        objective_value=obj_best,
    )
