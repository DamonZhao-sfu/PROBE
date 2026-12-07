from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from probe.oracle.ledger import (
    BudgetedOracle,
    OracleLedger,
    PreparationLedger,
    binary_labels_or_raise,
)

FILTER_SYSTEM_PROMPT = (
    "You are a helpful data analyst. You will receive data and a query. "
    "Answer ONLY 'True' or 'False'."
)

JOIN_SYSTEM_PROMPT = (
    "You are a helpful data analyst. You will receive data from two tables and a query. "
    "Answer ONLY 'True' or 'False'."
)


def parse_binary_response(content: str | None) -> int | None:
    text = content or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")
    first = text.strip().lower().split("\n", 1)[0].strip().rstrip(".")
    return {"true": 1, "false": 0}.get(first)


class OpenAIOracleRequest:
    def __init__(
        self,
        contents: dict[int, Any],
        *,
        model: str,
        base_url: str,
        system_prompt: str,
        max_tokens: int = 16,
        temperature: float = 0.0,
        timeout: float = 300.0,
        extra_body: dict | None = None,
    ) -> None:
        self.contents = contents
        self.model = model
        self.base_url = base_url.removesuffix("/chat/completions")
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.extra_body = extra_body or {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        self.client = None

    async def __aenter__(self) -> OpenAIOracleRequest:
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key="EMPTY",
            timeout=self.timeout,
            max_retries=0,
        )
        return self

    async def __aexit__(self, *args) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None

    async def __call__(self, candidate_id: int) -> tuple[int | None, dict]:
        if self.client is None:
            raise RuntimeError("OpenAIOracleRequest must be entered before use")
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.contents[candidate_id]},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            extra_body=self.extra_body,
        )
        raw = response.choices[0].message.content
        value = parse_binary_response(raw)
        usage = response.usage
        return value, {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }


class OracleSession:
    def __init__(
        self,
        n_candidates: int,
        *,
        preparation_limit: int | None = None,
        request_factory: Callable[[], Any] | None = None,
        label_fn: Callable[[Sequence[int]], Sequence[int]] | None = None,
        concurrency: int = 128,
        max_attempts: int = 1,
        system_prompt: str = FILTER_SYSTEM_PROMPT,
    ) -> None:
        self.n_candidates = int(n_candidates)
        if preparation_limit is None:
            self.ledger: OracleLedger = OracleLedger(self.n_candidates)
        else:
            self.ledger = PreparationLedger(self.n_candidates, int(preparation_limit))
        self.request_factory = request_factory
        self._label_fn = label_fn
        self.concurrency = concurrency
        self.max_attempts = max_attempts
        self.system_prompt = system_prompt
        self.llm_seconds = 0.0

    def label_ids(self, ids: Sequence[int], *, stage: str = "L") -> np.ndarray:
        id_list = [int(i) for i in ids]
        if not id_list:
            return np.zeros(0, dtype=np.int32)
        if any(i < 0 or i >= self.n_candidates for i in id_list):
            raise ValueError("candidate id out of bounds")

        t0 = time.perf_counter()
        try:
            if self._label_fn is not None:
                pending = []
                for cid in dict.fromkeys(id_list):
                    if cid in self.ledger.cache:
                        continue
                    if self.ledger.reserve(cid, stage):
                        pending.append(cid)
                if pending:
                    raw = list(self._label_fn(pending))
                    if len(raw) != len(pending):
                        raise ValueError("oracle response length mismatch")
                    for cid, val in zip(pending, raw):
                        self.ledger.record(cid, int(val) if val in (0, 1) else None)
                values = [self.ledger.cache.get(cid) for cid in id_list]
            elif self.request_factory is not None:
                async def _execute() -> list[int | None]:
                    async with self.request_factory() as request:
                        oracle = BudgetedOracle(
                            self.ledger,
                            request,
                            concurrency=self.concurrency,
                            max_attempts=self.max_attempts,
                        )
                        return await oracle.label(id_list, stage=stage)

                values = asyncio.run(_execute())
            else:
                raise ValueError("OracleSession requires label_fn or request_factory")
        finally:
            self.llm_seconds += time.perf_counter() - t0
        return binary_labels_or_raise(values)
