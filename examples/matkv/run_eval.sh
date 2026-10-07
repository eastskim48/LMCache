#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"
REPO_ROOT="${MATKV_REPO_ROOT}"
DOCUMENT_BOS="${DOCUMENT_BOS:-none}"
MODE="${MODE:-matkv}"
OUTPUT="${OUTPUT:-outputs/matkv_hotpotqa_${MODE}_${DOCUMENT_BOS}.jsonl}"

cd "${REPO_ROOT}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  conda run --no-capture-output -n "${MATKV_CONDA_ENV}" \
  python examples/matkv/eval.py \
  --mode "${MODE}" \
  --document-bos "${DOCUMENT_BOS}" \
  --dataset "${MATKV_DATASET_PATH}" \
  --model "${MATKV_MODEL_PATH}" \
  --embedding-model "${MATKV_EMBED_MODEL_PATH}" \
  --chunk-size "${MATKV_CHUNK_SIZE}" \
  --top-k "${MATKV_TOP_K}" \
  --server-host "${MATKV_SERVER_HOST}" \
  --server-port "${MATKV_SERVER_PORT}" \
  --server-http-host "${MATKV_SERVER_HTTP_HOST}" \
  --server-http-port "${MATKV_SERVER_HTTP_PORT}" \
  --output "${OUTPUT}" \
  "$@"
