# SPDX-License-Identifier: Apache-2.0
"""Prepare one empty SSD pool while the writable example server is running."""

# Standard
import time

# Third Party
from vllm import LLM, SamplingParams

# First Party
from lmcache.v1.multiprocess.plugin_modules.matkv import Pool

# Local
from .client import CHUNK_SIZE, MODEL, TOKENIZER, documents, engine, pool_path


def main() -> None:
    """Build a pool from independent full chunks, retaining the original documents."""
    path = pool_path()
    if any(path.iterdir()):
        raise ValueError("MATKV_POOL must point to an empty directory")
    pool = Pool(path, MODEL, CHUNK_SIZE, documents())
    with engine(CHUNK_SIZE + 16, kv_role="kv_producer") as llm:
        store_chunks(llm, pool)


def store_chunks(llm: LLM, pool: Pool) -> None:
    """Prefill each unique chunk in the producer engine and publish the SSD pool."""
    params = SamplingParams(max_tokens=1, temperature=0)
    for chunk, _ in pool.chunks():
        # Reserve the final token for logits.
        ids = chunk + [TOKENIZER.eos_token_id]
        llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
    publish(pool)


def publish(pool: Pool) -> None:
    """Wait for SSD writes before publishing the document manifest."""
    files = pool.files()
    deadline = time.monotonic() + 120
    while not all((pool.path / name).is_file() for name in files):
        if time.monotonic() > deadline:
            raise TimeoutError(
                "Missing SSD chunks. Check server pool, model and chunk size"
            )
        time.sleep(0.2)
    pool.publish()
    print(
        f"stored_chunks={len(files)} pool={pool.path}  "
        "Restart the server before querying."
    )


if __name__ == "__main__":
    main()
