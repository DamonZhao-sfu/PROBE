from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from probe.config import load_runtime_config
from probe.experiments.common import load_experiment_workloads, write_json
from probe.experiments.run_main import _run_system


def run_low_selectivity_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    bundles = load_experiment_workloads(
        mode, runtime_cfg, kind="low_selectivity", queries=queries, seed=seed
    )
    results: dict[str, dict[str, Any]] = {}

    for bundle in bundles:
        q_res: dict[str, Any] = {}
        for label, system, kwargs in (
            ("no_proxy", "no_proxy", {}),
            ("BARGAIN-A", "BARGAIN", {"target": 0.9}),
            ("ScaleDoc", "ScaleDoc", {"target": 0.9}),
            ("PROBE_10pct", "PROBE", {"budget_pct": 10.0, "alpha": 0.5}),
            ("PROBE_25pct", "PROBE", {"budget_pct": 25.0, "alpha": 0.5}),
        ):
            mask, d_rate, lat_s = _run_system(bundle, system, seed=seed, **kwargs)
            q_res[label] = {
                "f1": bundle.score_f1(mask),
                "delegation": d_rate,
                "latency_s": lat_s,
            }
        results[bundle.name] = q_res

    report = {
        "mode": mode,
        "seed": seed,
        "queries": results,
    }
    write_json(out_dir / "low_selectivity_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument(
        "--out", type=Path, default=Path("results/exp6_low_selectivity")
    )
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_low_selectivity_experiment(
        args.mode, args.out, queries=args.queries, seed=args.seed
    )


if __name__ == "__main__":
    main()
