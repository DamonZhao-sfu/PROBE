from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from probe.oracle.client import OracleSession

_BARGAIN_ROOT = str(Path(__file__).resolve().parents[2] / "third_party" / "bargain")


def _import_bargain():
    if _BARGAIN_ROOT not in sys.path:
        sys.path.insert(0, _BARGAIN_ROOT)
    from BARGAIN.models.AbstractModels import Oracle, Proxy
    from BARGAIN.process.BARGAIN_A import BARGAIN_A
    from BARGAIN.process.BARGAIN_P import BARGAIN_P

    return Proxy, Oracle, BARGAIN_A, BARGAIN_P


def run_bargain_on_scores(
    scores: np.ndarray,
    oracle: OracleSession,
    *,
    mode: str = "A",
    target: float = 0.9,
    delta: float = 0.1,
    seed: int = 0,
    known_indices: np.ndarray | None = None,
    known_values: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    mode_u = mode.strip().upper()
    if mode_u not in ("A", "P"):
        raise ValueError(f"BARGAIN mode must be 'A' or 'P', got {mode!r}")

    Proxy, Oracle, BargainA, BargainP = _import_bargain()
    f = np.clip(np.asarray(scores, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n = int(f.size)
    pred = (f >= 0.5).astype(int)
    conf = np.where(pred == 1, f, 1.0 - f)

    known: dict[int, int] = {}
    if known_indices is not None and known_values is not None:
        for i, v in zip(
            np.asarray(known_indices, dtype=int).tolist(),
            np.asarray(known_values, dtype=int).tolist(),
        ):
            known[i] = v
            oracle.ledger.cache[i] = v

    requested: set[int] = set()

    def _oracle_labels(ids: Sequence[int]) -> np.ndarray:
        id_list = [int(i) for i in ids]
        if not id_list:
            return np.zeros(0, dtype=int)
        requested.update(id_list)
        return oracle.label_ids(id_list, stage="bargain_route").astype(int)

    class _ScoreProxy(Proxy):
        def get_preds_and_scores(self, indxs: list, data_records: list):
            idx = np.asarray(indxs, dtype=int)
            return pred[idx], conf[idx]

    class _SessionOracle(Oracle):
        def get_pred(self, data_records: list, indxs: list | None = None) -> np.ndarray:
            return _oracle_labels([] if indxs is None else list(indxs))

        def is_answer_correct(
            self, data_indxs: list, data_records: list, proxy_output_at_indxs: list
        ) -> np.ndarray:
            truth = _oracle_labels(list(data_indxs))
            return truth == np.asarray(proxy_output_at_indxs, dtype=int)

    records = np.arange(n)
    t0 = time.perf_counter()
    if mode_u == "A":
        algo = BargainA(
            _ScoreProxy(verbose=False),
            _SessionOracle(verbose=False),
            target=float(target),
            delta=float(delta),
            seed=int(seed),
            verbose=False,
        )
        out, _ = algo.process(records, return_oracle_usage=True)
        mask = np.asarray(out, dtype=int) == 1
    else:
        algo = BargainP(
            _ScoreProxy(verbose=False),
            _SessionOracle(verbose=False),
            delta=float(delta),
            target=float(target),
            budget=n,
            seed=int(seed),
        )
        mask = np.zeros(n, dtype=bool)
        selected = np.asarray(algo.process(records), dtype=int)
        if selected.size > 0:
            mask[selected] = True
    elapsed = time.perf_counter() - t0

    for i, v in known.items():
        mask[i] = v == 1
    for i, v in oracle.ledger.cache.items():
        if 0 <= i < n:
            mask[i] = v == 1

    return mask, {
        "mode": mode_u,
        "target": float(target),
        "delta": float(delta),
        "new_calls": len(requested - set(known)),
        "elapsed_s": elapsed,
    }
