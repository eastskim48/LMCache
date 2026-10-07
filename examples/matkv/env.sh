#!/usr/bin/env bash
# Shared environment loader for the MatKV example scripts.

MATKV_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MATKV_REPO_ROOT="$(cd -- "${MATKV_SCRIPT_DIR}/../.." && pwd)"
MATKV_ENV_FILE="${MATKV_ENV_FILE:-${MATKV_REPO_ROOT}/.env.matkv}"

MATKV_ENV_NAMES=(
  MATKV_CONDA_ENV
  MATKV_DATASET_PATH
  MATKV_MODEL_PATH
  MATKV_EMBED_MODEL_PATH
  MATKV_CACHE_ROOT
  MATKV_SERVER_HOST
  MATKV_SERVER_BIND_HOST
  MATKV_SERVER_PORT
  MATKV_SERVER_HTTP_HOST
  MATKV_SERVER_HTTP_PORT
  MATKV_CHUNK_SIZE
  MATKV_TOP_K
)

declare -A MATKV_EXISTING_VALUES=()
declare -A MATKV_WAS_SET=()
for MATKV_ENV_NAME in "${MATKV_ENV_NAMES[@]}"; do
  if [[ -v "${MATKV_ENV_NAME}" ]]; then
    MATKV_WAS_SET["${MATKV_ENV_NAME}"]=1
    MATKV_EXISTING_VALUES["${MATKV_ENV_NAME}"]="${!MATKV_ENV_NAME}"
  fi
done

if [[ -f "${MATKV_ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${MATKV_ENV_FILE}"
  set +a
fi

# Explicit shell variables override values loaded from the file.
for MATKV_ENV_NAME in "${MATKV_ENV_NAMES[@]}"; do
  if [[ -n "${MATKV_WAS_SET[${MATKV_ENV_NAME}]:-}" ]]; then
    printf -v "${MATKV_ENV_NAME}" '%s' \
      "${MATKV_EXISTING_VALUES[${MATKV_ENV_NAME}]}"
    export "${MATKV_ENV_NAME}"
  fi
done

: "${MATKV_CONDA_ENV:=lmcache}"
: "${MATKV_DATASET_PATH:=${MATKV_REPO_ROOT}/data/LongBench-HotpotQA}"
: "${MATKV_MODEL_PATH:=meta-llama/Llama-3.1-8B-Instruct}"
: "${MATKV_EMBED_MODEL_PATH:=BAAI/bge-small-en-v1.5}"
: "${MATKV_CACHE_ROOT:=${MATKV_REPO_ROOT}/local_disk/matkv_hotpotqa}"
: "${MATKV_SERVER_HOST:=tcp://127.0.0.1}"
: "${MATKV_SERVER_BIND_HOST:=127.0.0.1}"
: "${MATKV_SERVER_PORT:=6555}"
: "${MATKV_SERVER_HTTP_HOST:=127.0.0.1}"
: "${MATKV_SERVER_HTTP_PORT:=7555}"
: "${MATKV_CHUNK_SIZE:=1024}"
: "${MATKV_TOP_K:=5}"

export MATKV_CONDA_ENV MATKV_DATASET_PATH MATKV_MODEL_PATH
export MATKV_EMBED_MODEL_PATH MATKV_CACHE_ROOT MATKV_SERVER_HOST
export MATKV_SERVER_BIND_HOST MATKV_SERVER_PORT MATKV_SERVER_HTTP_HOST
export MATKV_SERVER_HTTP_PORT MATKV_CHUNK_SIZE MATKV_TOP_K
