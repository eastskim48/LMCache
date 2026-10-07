#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"
REPO_ROOT="${MATKV_REPO_ROOT}"
DOCUMENT_BOS="${DOCUMENT_BOS:-none}"
OUTPUT="${OUTPUT:-outputs/matkv_hotpotqa_vanilla_${DOCUMENT_BOS}.jsonl}"

cd "${REPO_ROOT}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  conda run --no-capture-output -n "${MATKV_CONDA_ENV}" \
  python examples/matkv/eval.py \
  --mode vanilla \
  --document-bos "${DOCUMENT_BOS}" \
  --dataset "${MATKV_DATASET_PATH}" \
  --model "${MATKV_MODEL_PATH}" \
  --embedding-model "${MATKV_EMBED_MODEL_PATH}" \
  --chunk-size "${MATKV_CHUNK_SIZE}" \
  --top-k "${MATKV_TOP_K}" \
  --output "${OUTPUT}" \
  "$@"
