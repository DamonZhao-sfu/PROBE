from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from numbers import Real
from threading import Lock, RLock

import numpy as np

PREPARATION_STAGES = frozenset(("L", "A", "training", "calibration"))
ROUTING_STAGES = frozenset(("D", "fallback", "bargain_route"))


def _is_binary(value: object) -> bool:
    return isinstance(value, Real) and value in (0, 1)


class OracleLabelsUnavailable(RuntimeError):
    pass


@dataclass
class OracleLedger:
    limit: int
    used: int = 0
    http_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failures: int = 0
    cache: dict[int, int] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    _lock: Lock | RLock = field(default_factory=Lock, repr=False)
    _inflight: set[int] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        if self.limit < 0 or int(self.limit) != self.limit:
            raise ValueError("oracle limit must be a nonnegative integer")

    def reserve(self, candidate_id: int, stage: str, *, retry: bool = False) -> bool:
        with self._lock:
            if (
                candidate_id in self.cache
                or candidate_id in self._inflight
                or self.used >= self.limit
            ):
                return False
            self._inflight.add(candidate_id)
            self.used += 1
            self.http_requests += 1
            self.events.append(
                {
                    "id": int(candidate_id),
                    "stage": stage,
                    "retry": retry,
                    "attempt": self.used,
                }
            )
            return True

    def record(
        self, candidate_id: int, label: int | None, usage: dict | None = None
    ) -> None:
        with self._lock:
            self._inflight.discard(candidate_id)
            info = usage or {}
            self.prompt_tokens += int(info.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(info.get("completion_tokens", 0) or 0)
            if _is_binary(label):
                self.cache[int(candidate_id)] = int(label)
            else:
                self.failures += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "limit": self.limit,
                "candidate_attempts": self.used,
                "http_requests": self.http_requests,
                "unique_labels": len(self.cache),
                "failures": self.failures,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "remaining": self.limit - self.used,
            }


class PreparationLedger(OracleLedger):
    def __init__(self, n_candidates: int, preparation_limit: int) -> None:
        super().__init__(limit=n_candidates)
        self._lock = RLock()
        self.preparation_limit = int(preparation_limit)
        self.preparation_used = 0
        self._attempted: set[int] = set()
        if not 0 <= self.preparation_limit <= n_candidates:
            raise ValueError("preparation_limit must lie in [0, n_candidates]")

    def reserve(self, candidate_id: int, stage: str, *, retry: bool = False) -> bool:
        with self._lock:
            if stage not in PREPARATION_STAGES and stage not in ROUTING_STAGES:
                raise ValueError(f"unclassified oracle stage: {stage}")
            if candidate_id in self._attempted:
                return False
            is_prep = stage in PREPARATION_STAGES
            if is_prep and self.preparation_used >= self.preparation_limit:
                return False
            ok = super().reserve(candidate_id, stage, retry=retry)
            if ok:
                self._attempted.add(candidate_id)
                self.preparation_used += int(is_prep)
            return ok

    def snapshot(self) -> dict:
        with self._lock:
            snap = super().snapshot()
            snap.update(
                {
                    "preparation_limit": self.preparation_limit,
                    "preparation_attempts": self.preparation_used,
                    "routing_attempts": self.used - self.preparation_used,
                }
            )
            return snap


class BudgetedOracle:
    def __init__(
        self,
        ledger: OracleLedger,
        request,
        *,
        concurrency: int = 128,
        max_attempts: int = 1,
    ) -> None:
        if concurrency < 1 or max_attempts < 1:
            raise ValueError("concurrency and max_attempts must be positive")
        self.ledger = ledger
        self.request = request
        self.concurrency = concurrency
        self.max_attempts = max_attempts
        self._batch_lock = asyncio.Lock()

    async def label(self, ids: list[int], *, stage: str) -> list[int | None]:
        async with self._batch_lock:
            sem = asyncio.Semaphore(self.concurrency)

            async def one(key: int) -> None:
                if key in self.ledger.cache:
                    return
                async with sem:
                    for attempt in range(self.max_attempts):
                        if not self.ledger.reserve(key, stage, retry=attempt > 0):
                            return
                        try:
                            value, usage = await self.request(key)
                        except Exception:
                            value, usage = None, {}
                        self.ledger.record(key, value, usage)
                        if _is_binary(value):
                            return

            await asyncio.gather(*(one(int(k)) for k in dict.fromkeys(ids)))
            return [self.ledger.cache.get(int(k)) for k in ids]


def binary_labels_or_raise(values) -> np.ndarray:
    seq = list(values)
    if any(not np.isscalar(y) or y not in (0, 1) for y in seq):
        raise OracleLabelsUnavailable("oracle returned unresolved labels")
    return np.asarray(seq, dtype=np.int32)
