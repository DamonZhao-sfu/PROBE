#!/usr/bin/env bash
set -euo pipefail

export PROBE_NUM_THREADS="${PROBE_NUM_THREADS:-2}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

echo "[1/5] Shell syntax check"
for sh_file in "${REPO_ROOT}"/scripts/*.sh; do
  bash -n "${sh_file}"
done

echo "[2/5] Python compile and import check"
"${PYTHON_BIN}" -m compileall -q "${REPO_ROOT}/probe"
"${PYTHON_BIN}" -c "
import probe
import probe.config
import probe.oracle.ledger
import probe.oracle.client
import probe.sampling.strata
import probe.sampling.clusters
import probe.sampling.sas
import probe.sampling.baselines
import probe.refinement.graph
import probe.refinement.propagate
import probe.routing.calibration_sample
import probe.routing.platt
import probe.routing.gam
import probe.routing.router
import probe.routing.cascade
import probe.representations.features
import probe.representations.cross_encoder
import probe.representations.bi_encoder
import probe.engine.pipeline
import probe.engine.spark_ops
import probe.baselines.systems
import probe.baselines.bargain_refined
import probe.baselines.scaledoc_adapter
import probe.data.synthetic
import probe.data.workloads
import probe.experiments.common
import probe.experiments.run_main
import probe.experiments.run_tradeoff
import probe.experiments.run_ablations
import probe.experiments.run_sensitivity
import probe.experiments.run_timing
import probe.experiments.run_low_selectivity
import probe.experiments.plots
print('All probe modules imported successfully.')
"

echo "[3/5] Dry-run check of setup, model download, and service scripts"
bash "${REPO_ROOT}/scripts/setup_env.sh" --dry-run
bash "${REPO_ROOT}/scripts/download_models.sh" --dry-run
bash "${REPO_ROOT}/scripts/start_services.sh" --dry-run

echo "[4/5] End-to-end smoke execution of Experiments 1-6"
SMOKE_OUT="${PROBE_RESULTS_DIR}/smoke_run"
rm -rf "${SMOKE_OUT}"
PROBE_RESULTS_DIR="${SMOKE_OUT}" bash "${REPO_ROOT}/scripts/run_all.sh" --smoke
"${PYTHON_BIN}" -m probe.experiments.plots --results "${SMOKE_OUT}" --out "${SMOKE_OUT}/figures"

echo "[5/5] Verifying generated smoke artifacts and paper invariants"
for f in \
  "${SMOKE_OUT}/exp1_main/main_summary.json" \
  "${SMOKE_OUT}/exp2_tradeoff/tradeoff_summary.json" \
  "${SMOKE_OUT}/exp3_ablations/ablations_summary.json" \
  "${SMOKE_OUT}/exp4_sensitivity/sensitivity_summary.json" \
  "${SMOKE_OUT}/exp5_timing/timing_summary.json" \
  "${SMOKE_OUT}/exp6_low_selectivity/low_selectivity_summary.json" \
  "${SMOKE_OUT}/figures/fig_sys_quality.pdf" \
  "${SMOKE_OUT}/figures/sampling_ablation.pdf" \
  "${SMOKE_OUT}/figures/fig_time_breakdown.pdf"; do
  test -s "${f}" || { echo "Missing smoke artifact: ${f}" >&2; exit 1; }
done

"${PYTHON_BIN}" - "${SMOKE_OUT}" <<'PY'
import json
import sys
from pathlib import Path

smoke_out = Path(sys.argv[1])

exp1 = json.loads((smoke_out / "exp1_main" / "main_summary.json").read_text())
for sys_name in ("no_proxy", "LOTUS", "BARGAIN", "ScaleDoc", "CSV", "UQE", "PROBE"):
    assert sys_name in exp1["summary"], f"missing system {sys_name}"
assert "all_queries" in exp1["bootstrap_groups"]

exp2 = json.loads((smoke_out / "exp2_tradeoff" / "tradeoff_summary.json").read_text())
assert "PROBE_quality_first" in exp2["summary"] and "PROBE_cost_first" in exp2["summary"]

exp3 = json.loads((smoke_out / "exp3_ablations" / "ablations_summary.json").read_text())
assert set(exp3["sampling_ablation"].keys()) == {"sas", "uniform", "stratified", "top_k", "uqe_active"}
assert set(exp3["refinement_ablation"].keys()) == {"lr", "bias_diffusion", "full_refinement"}
assert set(exp3["calibration_ablation"].keys()) == {
    "PROBE_platt", "PROBE_gam", "PROBE_none", "PROBE+BARGAIN-A", "PROBE+BARGAIN-P"
}

exp4 = json.loads((smoke_out / "exp4_sensitivity" / "sensitivity_summary.json").read_text())
assert len(exp4["representation_sensitivity"]) == 4
assert len(exp4["expert_sensitivity"]) == 4

exp5 = json.loads((smoke_out / "exp5_timing" / "timing_summary.json").read_text())
assert abs(sum(exp5["mean_normalized"].values()) - 1.0) < 1e-6

exp6 = json.loads((smoke_out / "exp6_low_selectivity" / "low_selectivity_summary.json").read_text())
assert set(exp6["queries"].keys()) == {"cars_q7", "ecomm_q6", "movie_q5"}
print("All smoke artifact schema and paper-invariant checks PASSED.")
PY

echo "PROBE VLDB artifact smoke test PASSED."
