from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from probe.baselines.bargain_refined import run_bargain_on_scores
from probe.baselines.scaledoc_adapter import run_scaledoc_smoke, run_scaledoc_upstream
from probe.oracle.client import OracleSession
from probe.sampling.baselines import sample_uqe_active


@dataclass
class BaselineResult:
    system: str
    predictions: np.ndarray
    delegation_rate: float
    elapsed_s: float
    metadata: dict[str, Any]


def run_no_proxy_baseline(
    n_candidates: int, oracle: OracleSession
) -> BaselineResult:
    t0 = time.perf_counter()
    labels = oracle.label_ids(list(range(n_candidates)), stage="fallback")
    return BaselineResult(
        system="no_proxy",
        predictions=(labels == 1),
        delegation_rate=1.0,
        elapsed_s=time.perf_counter() - t0,
        metadata={"n_calls": n_candidates},
    )


def run_uqe_baseline(
    embeddings: np.ndarray,
    oracle: OracleSession,
    *,
    budget_pct: float = 10.0,
    batch_size: int = 16,
    seed: int = 0,
) -> BaselineResult:
    t0 = time.perf_counter()
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    budget = int(n * budget_pct / 100.0)
    ids, y = sample_uqe_active(
        x,
        lambda batch: oracle.label_ids(batch, stage="L"),
        budget,
        batch_size=batch_size,
        seed=seed,
    )
    if np.unique(y).size < 2:
        val = bool(y[0] == 1) if y.size > 0 else False
        mask = np.full(n, val, dtype=bool)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=int(seed))
        clf.fit(x[ids], y)
        mask = clf.predict(x).astype(bool)
    mask[ids] = y == 1
    return BaselineResult(
        system="UQE",
        predictions=mask,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
        elapsed_s=time.perf_counter() - t0,
        metadata={"budget": budget, "n_labeled": int(ids.size)},
    )


def run_csv_baseline(
    embeddings: np.ndarray,
    oracle: OracleSession,
    *,
    budget_pct: float = 10.0,
    consensus: float = 0.9,
    max_depth: int = 3,
    seed: int = 0,
) -> BaselineResult:
    t0 = time.perf_counter()
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    frac = float(budget_pct) / 100.0
    rng = np.random.default_rng(int(seed))
    mask = np.zeros(n, dtype=bool)

    def recurse(pool: np.ndarray, depth: int) -> None:
        if pool.size == 0:
            return
        k_clusters = min(4 if depth == 0 else 2, pool.size)
        assign = KMeans(
            n_clusters=k_clusters, random_state=int(seed), n_init=10
        ).fit_predict(x[pool])
        for cid in range(k_clusters):
            members = pool[assign == cid]
            if members.size == 0:
                continue
            sample_n = min(members.size, max(1, int(frac * members.size)))
            sampled = rng.choice(members, size=sample_n, replace=False)
            labels = oracle.label_ids(sampled.tolist(), stage="L")
            mask[sampled] = labels == 1
            remaining = np.setdiff1d(members, sampled)
            if remaining.size == 0:
                continue
            rate = float(labels.mean())
            if rate >= consensus:
                mask[remaining] = True
            elif rate <= 1.0 - consensus:
                mask[remaining] = False
            elif depth + 1 >= max_depth:
                mask[remaining] = (
                    oracle.label_ids(remaining.tolist(), stage="fallback") == 1
                )
            else:
                recurse(remaining, depth + 1)

    recurse(np.arange(n, dtype=np.int64), 0)
    return BaselineResult(
        system="CSV",
        predictions=mask,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
        elapsed_s=time.perf_counter() - t0,
        metadata={"sample_fraction": frac, "consensus": consensus, "max_depth": max_depth},
    )


def _lotus_cascade_from_scores(
    scores: np.ndarray,
    oracle: OracleSession,
    *,
    target: float = 0.9,
    delta: float = 0.1,
    sampling_percentage: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    from third_party.lotus.cascade_utils import (
        CascadeArgs,
        importance_sampling,
        learn_cascade_thresholds,
    )

    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = s.size
    if n == 0 or s.sum() <= 0.0:
        labels = oracle.label_ids(list(range(n)), stage="fallback")
        return labels == 1, {"status": "full_oracle_fallback"}

    args = CascadeArgs(
        recall_target=float(target),
        precision_target=float(target),
        failure_probability=float(delta),
        sampling_percentage=float(sampling_percentage),
        cascade_IS_random_seed=int(seed),
        cascade_IS_max_sample_range=n,
    )
    sample, correction = importance_sampling(s, args)
    if len(sample) == 0:
        labels = oracle.label_ids(list(range(n)), stage="fallback")
        return labels == 1, {"status": "empty_sample_full_oracle"}

    cal_y = oracle.label_ids(sample.tolist(), stage="A").astype(bool)
    (high, low), _ = learn_cascade_thresholds(
        [float(s[i]) for i in sample],
        cal_y.tolist(),
        correction[sample],
        args,
    )
    mask = s >= high
    routed = np.flatnonzero((s > low) & (s < high))
    if routed.size > 0:
        mask[routed] = oracle.label_ids(routed.tolist(), stage="D") == 1
    for cid, val in oracle.ledger.cache.items():
        if 0 <= cid < n:
            mask[cid] = val == 1
    return mask, {"low": float(low), "high": float(high), "n_routed": int(routed.size)}


def _lotus_filter_logprobs(
    messages: list[Any],
    system_prompt: str,
    proxy_url: str,
    proxy_model: str,
    concurrency: int = 128,
) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(
        base_url=proxy_url.removesuffix("/chat/completions"),
        api_key="EMPTY",
        max_retries=0,
    )

    def _one(i: int) -> float:
        resp = client.chat.completions.create(
            model=proxy_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": messages[i]},
            ],
            temperature=0.0,
            max_tokens=16,
            top_p=1.0,
            logprobs=True,
            top_logprobs=20,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        lp = resp.choices[0].logprobs
        if lp is None:
            raise RuntimeError("LOTUS proxy must return token logprobs")
        for tok in lp.content:
            choices = {t.token: float(np.exp(t.logprob)) for t in tok.top_logprobs}
            if "True" in choices and "False" in choices:
                return choices["True"] / (choices["True"] + choices["False"])
        return float(any(t.token == "True" for t in lp.content))

    probs: list[float] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for start in range(0, len(messages), concurrency):
            ids = list(range(start, min(len(messages), start + concurrency)))
            probs.extend(pool.map(_one, ids))
    return np.asarray(probs, dtype=np.float64)


def run_lotus_baseline(
    *,
    operator: str,
    oracle: OracleSession,
    target: float = 0.9,
    delta: float = 0.1,
    sampling_percentage: float = 0.1,
    seed: int = 0,
    join_similarity: np.ndarray | None = None,
    filter_probs: np.ndarray | None = None,
    messages: list[Any] | None = None,
    proxy_url: str | None = None,
    proxy_model: str | None = None,
) -> BaselineResult:
    from third_party.lotus.cascade_utils import (
        CascadeArgs,
        calibrate_llm_logprobs,
        calibrate_sem_sim_join,
    )

    t0 = time.perf_counter()
    if operator == "join":
        if join_similarity is None:
            raise ValueError("LOTUS join requires join_similarity")
        scores = np.asarray(
            calibrate_sem_sim_join(np.asarray(join_similarity, dtype=float).reshape(-1).tolist()),
            dtype=np.float64,
        )
    else:
        if filter_probs is not None:
            raw_probs = np.asarray(filter_probs, dtype=np.float64).reshape(-1)
        elif messages is not None and proxy_url and proxy_model:
            raw_probs = _lotus_filter_logprobs(
                messages, oracle.system_prompt, proxy_url, proxy_model
            )
        else:
            raise ValueError("LOTUS filter requires filter_probs or proxy endpoint")
        args = CascadeArgs(
            recall_target=float(target),
            precision_target=float(target),
            failure_probability=float(delta),
            sampling_percentage=float(sampling_percentage),
            cascade_IS_random_seed=int(seed),
        )
        scores = np.asarray(calibrate_llm_logprobs(raw_probs.tolist(), args), dtype=np.float64)

    mask, meta = _lotus_cascade_from_scores(
        scores,
        oracle,
        target=target,
        delta=delta,
        sampling_percentage=sampling_percentage,
        seed=seed,
    )
    return BaselineResult(
        system="LOTUS",
        predictions=mask,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, mask.size)),
        elapsed_s=time.perf_counter() - t0,
        metadata=meta,
    )


def run_bargain_baseline(
    cosine_similarity: np.ndarray,
    oracle: OracleSession,
    *,
    target: float = 0.9,
    delta: float = 0.1,
    seed: int = 0,
) -> BaselineResult:
    t0 = time.perf_counter()
    sim = np.asarray(cosine_similarity, dtype=np.float64).reshape(-1)
    scores = np.clip(0.5 * (sim + 1.0), 0.0, 1.0)
    mask, meta = run_bargain_on_scores(
        scores, oracle, mode="A", target=target, delta=delta, seed=seed
    )
    return BaselineResult(
        system="BARGAIN",
        predictions=mask,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, mask.size)),
        elapsed_s=time.perf_counter() - t0,
        metadata=meta,
    )


def run_scaledoc_baseline(
    doc_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    oracle: OracleSession,
    *,
    target: float = 0.9,
    train_fraction: float = 0.05,
    calib_fraction: float = 0.05,
    seed: int = 0,
    source_root: Path | None = None,
    device: str = "cuda",
) -> BaselineResult:
    t0 = time.perf_counter()
    docs = np.asarray(doc_embeddings, dtype=np.float32)
    n = docs.shape[0]
    rng = np.random.default_rng(int(seed))
    n_train = min(n, max(1, int(train_fraction * n)))
    train_ids = np.sort(rng.choice(n, size=n_train, replace=False).astype(np.int64))
    train_y = oracle.label_ids(train_ids.tolist(), stage="training")

    def _label(ids, stage: str) -> np.ndarray:
        return oracle.label_ids(ids, stage=stage)

    if source_root is not None and (source_root / "src" / "model.py").is_file():
        mask, meta = run_scaledoc_upstream(
            source_root=source_root,
            doc_embeddings=docs,
            query_embedding=query_embedding,
            train_ids=train_ids,
            train_labels=train_y,
            label_fn=_label,
            target=target,
            calib_fraction=calib_fraction,
            seed=seed,
            device=device,
        )
    else:
        mask, meta = run_scaledoc_smoke(
            doc_embeddings=docs,
            train_ids=train_ids,
            train_labels=train_y,
            label_fn=_label,
            target=target,
            calib_fraction=calib_fraction,
            seed=seed,
        )

    return BaselineResult(
        system="ScaleDoc",
        predictions=mask,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
        elapsed_s=time.perf_counter() - t0,
        metadata=meta,
    )
