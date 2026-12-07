from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_main(results_dir: Path, out_dir: Path) -> None:
    path = results_dir / "exp1_main" / "main_summary.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    queries = list(data["per_query"].keys())
    systems = list(data["summary"].keys())
    x = np.arange(len(queries))
    width = 0.8 / max(1, len(systems))

    for metric, stem, ylabel in (
        ("f1_mean", "fig_sys_quality", "Mean F1"),
        ("speedup", "fig_sys_speedup", "Speedup over no-proxy"),
    ):
        fig, ax = plt.subplots(figsize=(12, 4))
        for i, sys_name in enumerate(systems):
            vals = [data["per_query"][q][sys_name][metric] for q in queries]
            pos = x - 0.4 + width * (i + 0.5)
            ax.bar(pos, vals, width, label=sys_name)
        ax.set_xticks(x, queries, rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.legend(ncol=len(systems), fontsize=8)
        _save(fig, out_dir, stem)


def plot_ablations(results_dir: Path, out_dir: Path) -> None:
    path = results_dir / "exp3_ablations" / "ablations_summary.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))

    for key, stem in (
        ("sampling_ablation", "sampling_ablation"),
        ("refinement_ablation", "graph_ablation"),
    ):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for arm, pts in data[key].items():
            xs = sorted(float(b) for b in pts)
            ys = [pts[str(b)] for b in xs]
            ax.plot(xs, ys, "o-", label=arm)
        ax.set_xlabel("Training-label budget (% of N)")
        ax.set_ylabel("Geometric-mean F1")
        ax.legend(fontsize=8)
        _save(fig, out_dir, stem)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for label, pts in data["calibration_ablation"].items():
        xs = [pt["latency_geomean_s"] for pt in pts]
        ys = [pt["f1_geomean"] for pt in pts]
        ax.plot(xs, ys, "o-", label=label)
    ax.set_xlabel("Geometric-mean latency (s)")
    ax.set_ylabel("Geometric-mean F1")
    ax.legend(fontsize=8)
    _save(fig, out_dir, "alpha_tradeoff")


def plot_timing(results_dir: Path, out_dir: Path) -> None:
    path = results_dir / "exp5_timing" / "timing_summary.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    queries = list(data["per_query"].keys())
    stages = data["stages"]
    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(queries))
    for st in stages:
        vals = np.array([data["per_query"][q]["normalized"][st] for q in queries])
        ax.bar(queries, vals, bottom=bottom, label=st.replace("_", " "))
        bottom += vals
    ax.set_ylabel("Normalized runtime fraction")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(ncol=4, fontsize=8)
    _save(fig, out_dir, "fig_time_breakdown")


def render_all_plots(results_dir: Path, out_dir: Path) -> None:
    plot_main(results_dir, out_dir)
    plot_ablations(results_dir, out_dir)
    plot_timing(results_dir, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    render_all_plots(args.results, args.out)


if __name__ == "__main__":
    main()
