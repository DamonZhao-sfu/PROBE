#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

CMD=("${PYTHON_BIN}" -m probe.experiments.run_low_selectivity --mode "${MODE}" --out "${PROBE_RESULTS_DIR}/exp6_low_selectivity")
echo "+ ${CMD[*]}"
if [ "${DRY_RUN}" -eq 0 ]; then
  "${CMD[@]}"
fi
