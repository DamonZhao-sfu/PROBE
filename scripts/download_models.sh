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

mkdir -p "${PROBE_MODELS_DIR}"

download_hf() {
  local repo_id="$1"
  local target_dir="${PROBE_MODELS_DIR}/${repo_id//\//__}"
  echo "+ hf_download https://huggingface.co/${repo_id} -> ${target_dir}"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${repo_id}', local_dir='${target_dir}')"
  fi
}

download_hf "${PROBE_EXPERT_MODEL:-google/gemma-4-26B-A4B-it}"
download_hf "${PROBE_REPRESENTATION_MODEL:-Qwen/Qwen3-VL-Reranker-2B}"
download_hf "jinaai/jina-reranker-m0"
download_hf "google/siglip-base-patch16-224"
download_hf "openai/clip-vit-base-patch32"
download_hf "intfloat/e5-base-v2"
download_hf "${PROBE_LOTUS_PROXY_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
