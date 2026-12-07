from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from probe.config import ProbeConfig
from probe.oracle.client import OracleSession
from probe.refinement.graph import build_symmetric_knn_graph
from probe.refinement.propagate import fit_logistic_proxy, refine_scores
from probe.routing.cascade import run_calibrated_cascade
from probe.sampling.baselines import (
    sample_stratified_neyman,
    sample_top_k,
    sample_uniform,
    sample_uqe_active,
)
from probe.sampling.sas import selectivity_adaptive_sample


@dataclass
class ProbeExecutionResult:
    predictions: np.ndarray
    refined_scores: np.ndarray | None
    calibrated_probabilities: np.ndarray | None
    labeled_indices: np.ndarray
    calib_indices: np.ndarray
    routed_indices: np.ndarray
    delegation_rate: float
    whole_query_fallback: bool
    stage_seconds: dict[str, float]
    diagnostics: dict[str, Any]


def _acquire_training_sample(
    sampler: str,
    scores: np.ndarray,
    features: np.ndarray,
    oracle: OracleSession,
    budget_l: int,
    config: ProbeConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    def _label(ids) -> np.ndarray:
        return oracle.label_ids(ids, stage="L")

    if sampler == "sas":
        res = selectivity_adaptive_sample(scores, _label, budget_l, config.sampling)
        return (
            res.labeled_indices,
            res.labeled_values,
            {
                "pilot_branch": res.pilot.branch,
                "pilot_pi_low": res.pilot.pi_low,
                "trace": res.trace,
            },
        )
    if sampler == "uniform":
        ids, y = sample_uniform(
            len(scores), _label, budget_l, seed=config.sampling.seed
        )
        return ids, y, {}
    if sampler == "stratified":
        ids, y = sample_stratified_neyman(
            scores,
            _label,
            budget_l,
            m_train=config.sampling.m_train,
            f_pilot=config.sampling.f_pilot,
            seed=config.sampling.seed,
        )
        return ids, y, {}
    if sampler == "top_k":
        ids, y = sample_top_k(scores, _label, budget_l)
        return ids, y, {}
    if sampler == "uqe_active":
        ids, y = sample_uqe_active(
            features,
            _label,
            budget_l,
            c_lr=config.refinement.c_lr,
            seed=config.sampling.seed,
        )
        return ids, y, {}
    raise ValueError(f"unsupported sampler: {sampler}")


def execute_probe(
    *,
    features: np.ndarray,
    scores: np.ndarray,
    oracle: OracleSession,
    config: ProbeConfig | None = None,
    sampler: str = "sas",
    enable_refinement: bool = True,
    enable_homogeneity: bool = True,
    enable_calibration: bool = True,
    pre_sampled: tuple[np.ndarray, np.ndarray] | None = None,
    single_class_fallback: bool = True,
    embedding_seconds: float = 0.0,
) -> ProbeExecutionResult:
    cfg = config or ProbeConfig()
    x = np.asarray(features, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = int(x.shape[0])
    stages: dict[str, float] = {
        "embedding": float(embedding_seconds),
        "sampling": 0.0,
        "proxy_training": 0.0,
        "proxy_prediction": 0.0,
        "refinement": 0.0,
        "calibration": 0.0,
        "llm_calling": 0.0,
    }
    diag: dict[str, Any] = {}

    total_b = cfg.preparation_budget(n)
    if enable_calibration:
        b_l, b_a = cfg.calibration.split_budget(total_b)
    else:
        b_l, b_a = total_b, 0

    llm_before = oracle.llm_seconds
    t0 = time.perf_counter()
    if pre_sampled is not None:
        l_idx = np.asarray(pre_sampled[0], dtype=np.int64).reshape(-1)
        l_y = np.asarray(pre_sampled[1], dtype=np.int32).reshape(-1)
        for cid, y in zip(l_idx.tolist(), l_y.tolist()):
            oracle.ledger.cache[int(cid)] = int(y)
    else:
        l_idx, l_y, samp_diag = _acquire_training_sample(
            sampler, s, x, oracle, b_l, cfg
        )
        diag["sampling"] = samp_diag
    stages["sampling"] = max(
        0.0, time.perf_counter() - t0 - (oracle.llm_seconds - llm_before)
    )

    if np.unique(l_y).size < 2:
        if single_class_fallback:
            remaining = np.setdiff1d(np.arange(n, dtype=np.int64), l_idx)
            preds = np.zeros(n, dtype=bool)
            preds[l_idx] = l_y == 1
            if remaining.size > 0:
                rem_y = oracle.label_ids(remaining.tolist(), stage="fallback")
                preds[remaining] = rem_y == 1
            stages["llm_calling"] = oracle.llm_seconds
            return ProbeExecutionResult(
                predictions=preds,
                refined_scores=None,
                calibrated_probabilities=None,
                labeled_indices=l_idx,
                calib_indices=np.zeros(0, dtype=np.int64),
                routed_indices=remaining,
                delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
                whole_query_fallback=True,
                stage_seconds=stages,
                diagnostics=diag,
            )
        val = bool(l_y[0] == 1) if l_y.size > 0 else False
        preds = np.full(n, val, dtype=bool)
        preds[l_idx] = l_y == 1
        stages["llm_calling"] = oracle.llm_seconds
        return ProbeExecutionResult(
            predictions=preds,
            refined_scores=np.full(n, float(val), dtype=np.float64),
            calibrated_probabilities=None,
            labeled_indices=l_idx,
            calib_indices=np.zeros(0, dtype=np.int64),
            routed_indices=np.zeros(0, dtype=np.int64),
            delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
            whole_query_fallback=False,
            stage_seconds=stages,
            diagnostics=diag,
        )

    if not enable_refinement:
        z, fit_s, pred_s = fit_logistic_proxy(
            x, l_idx, l_y, c_lr=cfg.refinement.c_lr
        )
        stages["proxy_training"] = fit_s
        stages["proxy_prediction"] = pred_s
        preds = (z >= cfg.refinement.theta_ref).astype(bool)
        preds[l_idx] = l_y == 1
        stages["llm_calling"] = oracle.llm_seconds
        return ProbeExecutionResult(
            predictions=preds,
            refined_scores=z,
            calibrated_probabilities=None,
            labeled_indices=l_idx,
            calib_indices=np.zeros(0, dtype=np.int64),
            routed_indices=np.zeros(0, dtype=np.int64),
            delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
            whole_query_fallback=False,
            stage_seconds=stages,
            diagnostics=diag,
        )

    t_knn = time.perf_counter()
    graph = build_symmetric_knn_graph(x, k=cfg.refinement.knn_k)
    knn_s = time.perf_counter() - t_knn

    ref_cfg = (
        cfg.refinement
        if enable_homogeneity
        else replace(cfg.refinement, t2=0)
    )
    ref = refine_scores(x, graph, l_idx, l_y, ref_cfg)
    stages["proxy_training"] = ref.lr_fit_s
    stages["proxy_prediction"] = ref.lr_predict_s
    stages["refinement"] = knn_s + ref.propagation_s

    if not enable_calibration:
        preds = ref.refined_labels.copy()
        preds[l_idx] = l_y == 1
        stages["llm_calling"] = oracle.llm_seconds
        return ProbeExecutionResult(
            predictions=preds,
            refined_scores=ref.refined_scores,
            calibrated_probabilities=None,
            labeled_indices=l_idx,
            calib_indices=np.zeros(0, dtype=np.int64),
            routed_indices=np.zeros(0, dtype=np.int64),
            delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
            whole_query_fallback=False,
            stage_seconds=stages,
            diagnostics=diag,
        )

    llm_before = oracle.llm_seconds
    t_cal = time.perf_counter()

    def _fold_refine(tr_idx: np.ndarray, tr_y: np.ndarray) -> np.ndarray:
        return refine_scores(x, graph, tr_idx, tr_y, ref_cfg).refined_scores

    def _stage_label(ids, stage: str) -> np.ndarray:
        return oracle.label_ids(ids, stage=stage)

    cascade = run_calibrated_cascade(
        refined_scores=ref.refined_scores,
        refined_labels=ref.refined_labels,
        labeled_indices=l_idx,
        labeled_values=l_y,
        refine_fn=_fold_refine,
        label_ids=_stage_label,
        budget_a=b_a,
        config=cfg.calibration,
    )
    stages["calibration"] = max(
        0.0, time.perf_counter() - t_cal - (oracle.llm_seconds - llm_before)
    )
    stages["llm_calling"] = oracle.llm_seconds
    diag["cascade"] = cascade.diagnostics
    diag["cascade_status"] = cascade.status

    return ProbeExecutionResult(
        predictions=cascade.final_labels,
        refined_scores=ref.refined_scores,
        calibrated_probabilities=cascade.probabilities,
        labeled_indices=l_idx,
        calib_indices=cascade.calib_indices,
        routed_indices=cascade.routed_indices,
        delegation_rate=float(len(oracle.ledger.cache)) / float(max(1, n)),
        whole_query_fallback=False,
        stage_seconds=stages,
        diagnostics=diag,
    )
