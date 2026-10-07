#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"
DOCUMENT_BOS="${DOCUMENT_BOS:-none}"
CACHE_PATH="${MATKV_CACHE_ROOT}/bos_${DOCUMENT_BOS}_c${MATKV_CHUNK_SIZE}"

mkdir -p "${CACHE_PATH}"
exec conda run --no-capture-output -n "${MATKV_CONDA_ENV}" \
  lmcache server \
  --host "${MATKV_SERVER_BIND_HOST}" --port "${MATKV_SERVER_PORT}" \
  --http-host "${MATKV_SERVER_HTTP_HOST}" \
  --http-port "${MATKV_SERVER_HTTP_PORT}" \
  --chunk-size "${MATKV_CHUNK_SIZE}" --l1-size-gb 4 --eviction-policy LRU \
  --engine-type blend --supported-transfer-mode lmcache_driven \
  --l2-store-policy skip_l1 \
  --l2-adapter "{\"type\":\"fs\",\"base_path\":\"${CACHE_PATH}\"}" \
  --disable-observability
