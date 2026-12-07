#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")

bash "${SCRIPT_DIR}/exp1_main.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp2_tradeoff.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp3_ablations.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp4_sensitivity.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp5_timing.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp6_low_selectivity.sh" "${ARGS[@]}"
