from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe.baselines.bargain_refined import run_bargain_on_scores
from probe.config import CalibrationConfig, ProbeConfig, SamplingConfig, load_runtime_config
from probe.engine.pipeline import execute_probe
from probe.experiments.common import (
    expected_calibration_error,
    geometric_mean,
    load_experiment_workloads,
    write_json,
)

SAMPLING_POLICIES = ("sas", "uniform", "stratified", "top_k", "uqe_active")
REFINEMENT_STAGES = ("lr", "bias_diffusion", "full_refinement")
CALIBRATORS = ("platt", "gam", "none")
ALPHAS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9)
BARGAIN_MODES = ("A", "P")
BARGAIN_TARGETS = (0.1, 0.3, 0.5, 0.7, 0.9)


def run_ablations_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    bundles = load_experiment_workloads(mode, runtime_cfg, kind="main", queries=queries)
    budgets = (5.0, 10.0, 15.0, 20.0, 25.0) if mode == "full" else (5.0, 15.0)
    alphas = ALPHAS if mode == "full" else (0.0, 0.5, 0.9)
    b_targets = BARGAIN_TARGETS if mode == "full" else (0.5, 0.9)

    sampling_out: dict[str, dict[str, float]] = {p: {} for p in SAMPLING_POLICIES}
    for policy in SAMPLING_POLICIES:
        for b in budgets:
            f1s = []
            for bundle in bundles:
                cfg = ProbeConfig(
                    budget_pct=b,
                    sampling=SamplingConfig(seed=seed),
                    calibration=CalibrationConfig(seed=seed),
                )
                oracle = bundle.make_oracle(preparation_limit=cfg.preparation_budget(bundle.n))
                res = execute_probe(
                    features=bundle.probe_features,
                    scores=bundle.probe_scores,
                    oracle=oracle,
                    config=cfg,
                    sampler=policy,
                    enable_refinement=False,
                    enable_calibration=False,
                    single_class_fallback=False,
                )
                f1s.append(bundle.score_f1(res.predictions))
            sampling_out[policy][str(b)] = geometric_mean(f1s)

    refinement_out: dict[str, dict[str, float]] = {s: {} for s in REFINEMENT_STAGES}
    for b in budgets:
        stage_f1s: dict[str, list[float]] = {s: [] for s in REFINEMENT_STAGES}
        for bundle in bundles:
            cfg = ProbeConfig(
                budget_pct=b,
                sampling=SamplingConfig(seed=seed),
                calibration=CalibrationConfig(seed=seed),
            )
            base_oracle = bundle.make_oracle(
                preparation_limit=cfg.preparation_budget(bundle.n)
            )
            lr_res = execute_probe(
                features=bundle.probe_features,
                scores=bundle.probe_scores,
                oracle=base_oracle,
                config=cfg,
                sampler="sas",
                enable_refinement=False,
                enable_calibration=False,
                single_class_fallback=False,
            )
            shared = (lr_res.labeled_indices, np.array(
                [base_oracle.ledger.cache[int(i)] for i in lr_res.labeled_indices],
                dtype=np.int32,
            ))
            stage_f1s["lr"].append(bundle.score_f1(lr_res.predictions))

            for stage, hom in (("bias_diffusion", False), ("full_refinement", True)):
                st_oracle = bundle.make_oracle()
                st_res = execute_probe(
                    features=bundle.probe_features,
                    scores=bundle.probe_scores,
                    oracle=st_oracle,
                    config=cfg,
                    sampler="sas",
                    enable_refinement=True,
                    enable_homogeneity=hom,
                    enable_calibration=False,
                    pre_sampled=shared,
                    single_class_fallback=False,
                )
                stage_f1s[stage].append(bundle.score_f1(st_res.predictions))
        for stage in REFINEMENT_STAGES:
            refinement_out[stage][str(b)] = geometric_mean(stage_f1s[stage])

    calibration_out: dict[str, list[dict[str, Any]]] = {}
    for cal in CALIBRATORS:
        curve = []
        for alpha in alphas:
            f1s, lats, eces = [], [], []
            for bundle in bundles:
                cfg = ProbeConfig(
                    budget_pct=10.0,
                    sampling=SamplingConfig(seed=seed),
                    calibration=CalibrationConfig(
                        alpha=alpha, calibrator=cal, seed=seed
                    ),
                )
                oracle = bundle.make_oracle(
                    preparation_limit=cfg.preparation_budget(bundle.n)
                )
                res = execute_probe(
                    features=bundle.probe_features,
                    scores=bundle.probe_scores,
                    oracle=oracle,
                    config=cfg,
                    embedding_seconds=bundle.embedding_seconds,
                )
                f1s.append(bundle.score_f1(res.predictions))
                lats.append(max(sum(res.stage_seconds.values()), 1e-6))
                if res.calibrated_probabilities is not None:
                    elig = np.ones(bundle.n, dtype=bool)
                    elig[res.labeled_indices] = False
                    elig[res.calib_indices] = False
                    if elig.any():
                        eces.append(
                            expected_calibration_error(
                                bundle.ground_truth[elig],
                                res.calibrated_probabilities[elig],
                            )
                        )
            curve.append(
                {
                    "alpha": alpha,
                    "f1_geomean": geometric_mean(f1s),
                    "latency_geomean_s": geometric_mean(lats),
                    "ece_mean": float(np.mean(eces)) if eces else None,
                }
            )
        calibration_out[f"PROBE_{cal}"] = curve

    for b_mode in BARGAIN_MODES:
        curve = []
        for target in b_targets:
            f1s, lats = [], []
            for bundle in bundles:
                cfg = ProbeConfig(
                    budget_pct=10.0,
                    sampling=SamplingConfig(seed=seed),
                    calibration=CalibrationConfig(seed=seed),
                )
                oracle = bundle.make_oracle()
                ref_res = execute_probe(
                    features=bundle.probe_features,
                    scores=bundle.probe_scores,
                    oracle=oracle,
                    config=cfg,
                    enable_refinement=True,
                    enable_calibration=False,
                    embedding_seconds=bundle.embedding_seconds,
                )
                if ref_res.refined_scores is None:
                    preds = ref_res.predictions
                    extra_s = 0.0
                else:
                    known_y = np.array(
                        [oracle.ledger.cache[int(i)] for i in ref_res.labeled_indices],
                        dtype=np.int32,
                    )
                    preds, meta = run_bargain_on_scores(
                        ref_res.refined_scores,
                        oracle,
                        mode=b_mode,
                        target=target,
                        delta=0.1,
                        seed=seed,
                        known_indices=ref_res.labeled_indices,
                        known_values=known_y,
                    )
                    extra_s = float(meta["elapsed_s"])
                f1s.append(bundle.score_f1(preds))
                lats.append(max(sum(ref_res.stage_seconds.values()) + extra_s, 1e-6))
            curve.append(
                {
                    "target": target,
                    "f1_geomean": geometric_mean(f1s),
                    "latency_geomean_s": geometric_mean(lats),
                }
            )
        calibration_out[f"PROBE+BARGAIN-{b_mode}"] = curve

    report = {
        "mode": mode,
        "seed": seed,
        "sampling_ablation": sampling_out,
        "refinement_ablation": refinement_out,
        "calibration_ablation": calibration_out,
    }
    write_json(out_dir / "ablations_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", type=Path, default=Path("results/exp3_ablations"))
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_ablations_experiment(args.mode, args.out, queries=args.queries, seed=args.seed)


if __name__ == "__main__":
    main()
