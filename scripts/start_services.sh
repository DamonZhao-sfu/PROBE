#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

EXPERT_MODEL="${PROBE_EXPERT_MODEL:-google/gemma-4-26B-A4B-it}"
LOTUS_PROXY_MODEL="${PROBE_LOTUS_PROXY_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"

echo "vLLM Expert Server: vllm serve ${EXPERT_MODEL} --port 8000 --data-parallel-size 2"
echo "vLLM LOTUS Filter Proxy: vllm serve ${LOTUS_PROXY_MODEL} --port 8004"

if [ "${DRY_RUN}" -eq 1 ]; then
  exit 0
fi

command -v vllm >/dev/null 2>&1 || { echo "vllm binary not found in PATH" >&2; exit 1; }
vllm serve "${EXPERT_MODEL}" --port 8000 --data-parallel-size 2 &
vllm serve "${LOTUS_PROXY_MODEL}" --port 8004 &
wait
