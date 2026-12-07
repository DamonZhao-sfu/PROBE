#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PROBE_DATA_DIR="${PROBE_DATA_DIR:-${REPO_ROOT}/data}"
export PROBE_RESULTS_DIR="${PROBE_RESULTS_DIR:-${REPO_ROOT}/results}"
export PROBE_MODELS_DIR="${PROBE_MODELS_DIR:-${REPO_ROOT}/models}"
export PROBE_NUM_THREADS="${PROBE_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${PROBE_NUM_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${PROBE_NUM_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${PROBE_NUM_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${PROBE_NUM_THREADS}}"

resolve_python() {
  if [ -n "${PROBE_PYTHON:-}" ]; then
    echo "${PROBE_PYTHON}"
  elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    echo "${REPO_ROOT}/.venv/bin/python"
  else
    command -v python3
  fi
}

PYTHON_BIN="$(resolve_python)"
