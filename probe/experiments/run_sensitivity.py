from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe.baselines.systems import run_no_proxy_baseline
from probe.config import (
    CalibrationConfig,
    ProbeConfig,
    SamplingConfig,
    load_json_config,
    load_runtime_config,
)
from probe.engine.pipeline import execute_probe
from probe.experiments.common import (
    geometric_mean,
    load_experiment_workloads,
    write_json,
)


def run_sensitivity_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    defaults = load_json_config("probe_default.json")
    rep_models = defaults["models"]["representations"]
    expert_models = defaults["models"]["experts"]

    rep_results: dict[str, Any] = {}
    for rep_label, spec in rep_models.items():
        if mode == "smoke":
            bundles = load_experiment_workloads(
                mode, runtime_cfg, kind="main", queries=queries, seed=seed
            )
            use_ce = spec["kind"] == "cross_encoder"
        else:
            bundles = load_experiment_workloads(
                mode,
                runtime_cfg,
                kind="main",
                queries=queries,
                representation_model=spec["model"],
                seed=seed,
            )
            use_ce = True

        f1s = []
        for bundle in bundles:
            cfg = ProbeConfig(
                budget_pct=10.0,
                sampling=SamplingConfig(seed=seed),
                calibration=CalibrationConfig(alpha=0.5, seed=seed),
            )
            oracle = bundle.make_oracle(
                preparation_limit=cfg.preparation_budget(bundle.n)
            )
            feats = bundle.probe_features if use_ce else bundle.baseline_features
            scores = bundle.probe_scores if use_ce else bundle.baseline_cosine
            res = execute_probe(
                features=feats,
                scores=scores,
                oracle=oracle,
                config=cfg,
                embedding_seconds=bundle.embedding_seconds,
            )
            f1s.append(bundle.score_f1(res.predictions))
        rep_results[rep_label] = {
            "model": spec["model"],
            "kind": spec["kind"],
            "f1_geomean": geometric_mean(f1s),
        }

    expert_results: dict[str, Any] = {}
    bundles = load_experiment_workloads(
        mode, runtime_cfg, kind="main", queries=queries, seed=seed
    )
    for exp_label, model_id in expert_models.items():
        probe_f1s, no_f1s, speedups = [], [], []
        for bundle in bundles:
            cfg = ProbeConfig(
                budget_pct=10.0,
                sampling=SamplingConfig(seed=seed),
                calibration=CalibrationConfig(alpha=0.5, seed=seed),
            )
            oracle_p = bundle.make_oracle(
                preparation_limit=cfg.preparation_budget(bundle.n),
                model=model_id,
            )
            res_p = execute_probe(
                features=bundle.probe_features,
                scores=bundle.probe_scores,
                oracle=oracle_p,
                config=cfg,
                embedding_seconds=bundle.embedding_seconds,
            )
            oracle_n = bundle.make_oracle(model=model_id)
            res_n = run_no_proxy_baseline(bundle.n, oracle_n)
            probe_f1s.append(bundle.score_f1(res_p.predictions))
            no_f1s.append(bundle.score_f1(res_n.predictions))
            p_lat = max(sum(res_p.stage_seconds.values()), 1e-6)
            n_lat = max(res_n.elapsed_s, 1e-6)
            speedups.append(n_lat / p_lat)
        expert_results[exp_label] = {
            "model": model_id,
            "probe_f1_geomean": geometric_mean(probe_f1s),
            "no_proxy_f1_geomean": geometric_mean(no_f1s),
            "speedup_geomean": geometric_mean(speedups),
        }

    report = {
        "mode": mode,
        "seed": seed,
        "representation_sensitivity": rep_results,
        "expert_sensitivity": expert_results,
    }
    write_json(out_dir / "sensitivity_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", type=Path, default=Path("results/exp4_sensitivity"))
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_sensitivity_experiment(args.mode, args.out, queries=args.queries, seed=args.seed)


if __name__ == "__main__":
    main()
