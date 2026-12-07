from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe.baselines.systems import (
    run_bargain_baseline,
    run_csv_baseline,
    run_lotus_baseline,
    run_no_proxy_baseline,
    run_scaledoc_baseline,
    run_uqe_baseline,
)
from probe.config import CalibrationConfig, ProbeConfig, SamplingConfig, load_runtime_config
from probe.engine.pipeline import execute_probe
from probe.experiments.common import (
    WorkloadBundle,
    bootstrap_summary,
    geometric_mean,
    load_experiment_workloads,
    paired_stratified_bootstrap,
    write_json,
)

SYSTEMS = ("no_proxy", "LOTUS", "BARGAIN", "ScaleDoc", "CSV", "UQE", "PROBE")


def _run_system(
    bundle: WorkloadBundle,
    system: str,
    *,
    seed: int,
    budget_pct: float = 10.0,
    target: float = 0.9,
    alpha: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    if system == "no_proxy":
        oracle = bundle.make_oracle()
        res = run_no_proxy_baseline(bundle.n, oracle)
        return res.predictions, res.delegation_rate, res.elapsed_s
    if system == "PROBE":
        cfg = ProbeConfig(
            budget_pct=budget_pct,
            sampling=SamplingConfig(seed=seed),
            calibration=CalibrationConfig(alpha=alpha, seed=seed),
        )
        oracle = bundle.make_oracle(preparation_limit=cfg.preparation_budget(bundle.n))
        res = execute_probe(
            features=bundle.probe_features,
            scores=bundle.probe_scores,
            oracle=oracle,
            config=cfg,
            embedding_seconds=bundle.embedding_seconds,
        )
        total_s = sum(res.stage_seconds.values())
        return res.predictions, res.delegation_rate, total_s
    if system == "UQE":
        oracle = bundle.make_oracle()
        res = run_uqe_baseline(
            bundle.baseline_features, oracle, budget_pct=budget_pct, seed=seed
        )
        return res.predictions, res.delegation_rate, res.elapsed_s
    if system == "CSV":
        oracle = bundle.make_oracle()
        res = run_csv_baseline(
            bundle.baseline_features, oracle, budget_pct=budget_pct, seed=seed
        )
        return res.predictions, res.delegation_rate, res.elapsed_s
    if system == "BARGAIN":
        oracle = bundle.make_oracle()
        res = run_bargain_baseline(
            bundle.baseline_cosine, oracle, target=target, delta=0.1, seed=seed
        )
        return res.predictions, res.delegation_rate, res.elapsed_s
    if system == "LOTUS":
        oracle = bundle.make_oracle()
        res = run_lotus_baseline(
            operator=bundle.operator,
            oracle=oracle,
            target=target,
            delta=0.1,
            sampling_percentage=0.1,
            seed=seed,
            join_similarity=bundle.baseline_cosine if bundle.operator == "join" else None,
            filter_probs=bundle.filter_probs if bundle.operator == "filter" else None,
            messages=bundle.messages,
            proxy_url=bundle.runtime_cfg.lotus_proxy_url,
            proxy_model=bundle.runtime_cfg.lotus_proxy_model,
        )
        return res.predictions, res.delegation_rate, res.elapsed_s
    if system == "ScaleDoc":
        oracle = bundle.make_oracle()
        res = run_scaledoc_baseline(
            bundle.baseline_features,
            bundle.baseline_query,
            oracle,
            target=target,
            train_fraction=0.05,
            calib_fraction=0.05,
            seed=seed,
            source_root=bundle.runtime_cfg.scaledoc_source,
            device=bundle.runtime_cfg.device,
        )
        return res.predictions, res.delegation_rate, res.elapsed_s
    raise ValueError(f"unknown system: {system}")


def run_main_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seeds: list[int] | None = None,
    n_boot: int = 10000,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    bundles = load_experiment_workloads(mode, runtime_cfg, kind="main", queries=queries)
    seed_list = seeds if seeds is not None else ([0, 1, 2, 3, 4] if mode == "full" else [0, 1, 2])
    eff_boot = n_boot if mode == "full" else min(n_boot, 200)

    per_query: dict[str, dict[str, Any]] = {}
    all_draws: dict[str, dict[str, np.ndarray]] = {}
    rare_queries: list[str] = []
    seed_draws = np.random.default_rng(0).integers(
        0, len(seed_list), size=(eff_boot, len(seed_list))
    )

    for q_idx, bundle in enumerate(bundles):
        per_query[bundle.name] = {}
        pred_arrays: dict[str, np.ndarray] = {}
        for system in SYSTEMS:
            f1s: list[float] = []
            dels: list[float] = []
            lats: list[float] = []
            preds: list[np.ndarray] = []
            for seed in seed_list:
                mask, d_rate, lat_s = _run_system(bundle, system, seed=seed)
                f1s.append(bundle.score_f1(mask))
                dels.append(d_rate)
                lats.append(max(lat_s, 1e-6))
                preds.append(mask)
            pred_arrays[system] = np.stack(preds, axis=0)
            per_query[bundle.name][system] = {
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "delegation_mean": float(np.mean(dels)),
                "latency_mean_s": float(np.mean(lats)),
            }
        no_proxy_lat = per_query[bundle.name]["no_proxy"]["latency_mean_s"]
        for system in SYSTEMS:
            per_query[bundle.name][system]["speedup"] = (
                no_proxy_lat / per_query[bundle.name][system]["latency_mean_s"]
            )
        all_draws[bundle.name] = paired_stratified_bootstrap(
            bundle.ground_truth,
            pred_arrays,
            n_boot=eff_boot,
            seed=q_idx + 1,
            seed_draws=seed_draws,
        )
        if int(bundle.ground_truth.sum()) < 20:
            rare_queries.append(bundle.name)

    summary_systems: dict[str, Any] = {}
    for system in SYSTEMS:
        summary_systems[system] = {
            "f1_geomean": geometric_mean(
                [per_query[b.name][system]["f1_mean"] for b in bundles]
            ),
            "delegation_geomean": geometric_mean(
                [per_query[b.name][system]["delegation_mean"] for b in bundles]
            ),
            "speedup_geomean": geometric_mean(
                [per_query[b.name][system]["speedup"] for b in bundles]
            ),
            "max_speedup": max(
                per_query[b.name][system]["speedup"] for b in bundles
            ),
        }

    groups: dict[str, Any] = {}
    for label, q_list in (
        ("all_queries", [b.name for b in bundles]),
        ("fewer_than_20_positives", rare_queries),
    ):
        if not q_list:
            continue
        group_draws = {
            sys_name: np.prod(
                [np.maximum(all_draws[q][sys_name], 1e-12) for q in q_list], axis=0
            )
            ** (1.0 / len(q_list))
            for sys_name in SYSTEMS
        }
        groups[label] = {
            "queries": q_list,
            "bootstrap": bootstrap_summary(group_draws, focus="PROBE"),
        }

    report = {
        "mode": mode,
        "seeds": seed_list,
        "per_query": per_query,
        "summary": summary_systems,
        "bootstrap_groups": groups,
    }
    write_json(out_dir / "main_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", type=Path, default=Path("results/exp1_main"))
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    run_main_experiment(args.mode, args.out, queries=args.queries, seeds=args.seeds)


if __name__ == "__main__":
    main()
