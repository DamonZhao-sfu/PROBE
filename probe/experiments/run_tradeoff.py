from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe.config import load_runtime_config
from probe.experiments.common import (
    geometric_mean,
    load_experiment_workloads,
    write_json,
)
from probe.experiments.run_main import _run_system

TARGET_SYSTEMS = ("LOTUS", "BARGAIN", "ScaleDoc")
BUDGET_SYSTEMS = ("CSV", "UQE")
TARGETS = (0.1, 0.3, 0.5, 0.7, 0.9)
BUDGETS_PCT = (5.0, 10.0, 15.0, 20.0, 25.0)


def select_best_operating_point(points: list[dict[str, Any]]) -> dict[str, Any]:
    max_f1 = max(pt["f1_mean"] for pt in points)
    tied = [pt for pt in points if abs(pt["f1_mean"] - max_f1) <= 1e-12]
    return min(tied, key=lambda pt: (pt["delegation_mean"], pt["latency_mean_s"]))


def run_tradeoff_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    bundles = load_experiment_workloads(mode, runtime_cfg, kind="main", queries=queries)
    seed_list = seeds if seeds is not None else ([0, 1, 2, 3, 4] if mode == "full" else [0, 1])
    targets = TARGETS if mode == "full" else (0.3, 0.9)
    budgets = BUDGETS_PCT if mode == "full" else (5.0, 15.0)

    curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    best_points: dict[str, dict[str, dict[str, Any]]] = {}

    for bundle in bundles:
        q = bundle.name
        curves[q] = {}
        best_points[q] = {}

        no_f1, no_lat = [], []
        for s in seed_list:
            m, _, lat = _run_system(bundle, "no_proxy", seed=s)
            no_f1.append(bundle.score_f1(m))
            no_lat.append(max(lat, 1e-6))
        best_points[q]["no_proxy"] = {
            "f1_mean": float(np.mean(no_f1)),
            "delegation_mean": 1.0,
            "latency_mean_s": float(np.mean(no_lat)),
        }

        for system in TARGET_SYSTEMS:
            pts = []
            for t in targets:
                f1s, dels, lats = [], [], []
                for s in seed_list:
                    m, d, lat = _run_system(bundle, system, seed=s, target=t)
                    f1s.append(bundle.score_f1(m))
                    dels.append(d)
                    lats.append(max(lat, 1e-6))
                pts.append(
                    {
                        "target": t,
                        "f1_mean": float(np.mean(f1s)),
                        "delegation_mean": float(np.mean(dels)),
                        "latency_mean_s": float(np.mean(lats)),
                    }
                )
            curves[q][system] = pts
            best_points[q][system] = select_best_operating_point(pts)

        for system in BUDGET_SYSTEMS:
            pts = []
            for b in budgets:
                f1s, dels, lats = [], [], []
                for s in seed_list:
                    m, d, lat = _run_system(bundle, system, seed=s, budget_pct=b)
                    f1s.append(bundle.score_f1(m))
                    dels.append(d)
                    lats.append(max(lat, 1e-6))
                pts.append(
                    {
                        "budget_pct": b,
                        "f1_mean": float(np.mean(f1s)),
                        "delegation_mean": float(np.mean(dels)),
                        "latency_mean_s": float(np.mean(lats)),
                    }
                )
            curves[q][system] = pts
            best_points[q][system] = select_best_operating_point(pts)

        for label, alpha in (("PROBE_quality_first", 0.9), ("PROBE_cost_first", 0.1)):
            pts = []
            for b in budgets:
                f1s, dels, lats = [], [], []
                for s in seed_list:
                    m, d, lat = _run_system(
                        bundle, "PROBE", seed=s, budget_pct=b, alpha=alpha
                    )
                    f1s.append(bundle.score_f1(m))
                    dels.append(d)
                    lats.append(max(lat, 1e-6))
                pts.append(
                    {
                        "budget_pct": b,
                        "alpha": alpha,
                        "f1_mean": float(np.mean(f1s)),
                        "delegation_mean": float(np.mean(dels)),
                        "latency_mean_s": float(np.mean(lats)),
                    }
                )
            curves[q][label] = pts
            best_points[q][label] = select_best_operating_point(pts)

    cols = (
        "no_proxy",
        *TARGET_SYSTEMS,
        *BUDGET_SYSTEMS,
        "PROBE_quality_first",
        "PROBE_cost_first",
    )
    summary = {
        col: {
            "f1_geomean": geometric_mean(
                [best_points[b.name][col]["f1_mean"] for b in bundles]
            ),
            "delegation_geomean": geometric_mean(
                [best_points[b.name][col]["delegation_mean"] for b in bundles]
            ),
            "latency_geomean_s": geometric_mean(
                [best_points[b.name][col]["latency_mean_s"] for b in bundles]
            ),
        }
        for col in cols
    }

    report = {
        "mode": mode,
        "seeds": seed_list,
        "curves": curves,
        "best_points": best_points,
        "summary": summary,
    }
    write_json(out_dir / "tradeoff_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", type=Path, default=Path("results/exp2_tradeoff"))
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    run_tradeoff_experiment(args.mode, args.out, queries=args.queries, seeds=args.seeds)


if __name__ == "__main__":
    main()
