from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from probe.config import CalibrationConfig, ProbeConfig, SamplingConfig, load_runtime_config
from probe.engine.pipeline import execute_probe
from probe.experiments.common import load_experiment_workloads, write_json

STAGE_KEYS = (
    "llm_calling",
    "embedding",
    "sampling",
    "calibration",
    "refinement",
    "proxy_training",
    "proxy_prediction",
)


def run_timing_experiment(
    mode: str,
    out_dir: Path,
    *,
    queries: list[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    runtime_cfg = load_runtime_config()
    bundles = load_experiment_workloads(
        mode, runtime_cfg, kind="main", queries=queries, seed=seed
    )
    per_query: dict[str, dict[str, Any]] = {}
    norm_matrix: list[list[float]] = []

    for bundle in bundles:
        cfg = ProbeConfig(
            budget_pct=10.0,
            sampling=SamplingConfig(seed=seed),
            calibration=CalibrationConfig(alpha=0.5, seed=seed),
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
        raw = {k: float(res.stage_seconds.get(k, 0.0)) for k in STAGE_KEYS}
        total = max(sum(raw.values()), 1e-9)
        norm = {k: raw[k] / total for k in STAGE_KEYS}
        norm_matrix.append([norm[k] for k in STAGE_KEYS])
        per_query[bundle.name] = {
            "total_seconds": total,
            "raw_seconds": raw,
            "normalized": norm,
        }

    mean_norm = np.mean(np.asarray(norm_matrix, dtype=np.float64), axis=0)
    report = {
        "mode": mode,
        "seed": seed,
        "stages": list(STAGE_KEYS),
        "per_query": per_query,
        "mean_normalized": {k: float(v) for k, v in zip(STAGE_KEYS, mean_norm)},
    }
    write_json(out_dir / "timing_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--out", type=Path, default=Path("results/exp5_timing"))
    parser.add_argument("--queries", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_timing_experiment(args.mode, args.out, queries=args.queries, seed=args.seed)


if __name__ == "__main__":
    main()
