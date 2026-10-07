#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"
REPO_ROOT="${MATKV_REPO_ROOT}"
DOCUMENT_BOS="${DOCUMENT_BOS:-none}"

cd "${REPO_ROOT}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  conda run --no-capture-output -n "${MATKV_CONDA_ENV}" \
  python examples/matkv/index.py \
  --document-bos "${DOCUMENT_BOS}" \
  --dataset "${MATKV_DATASET_PATH}" \
  --model "${MATKV_MODEL_PATH}" \
  --embedding-model "${MATKV_EMBED_MODEL_PATH}" \
  --chunk-size "${MATKV_CHUNK_SIZE}" \
  --top-k "${MATKV_TOP_K}" \
  "$@"
