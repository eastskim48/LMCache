# SPDX-License-Identifier: Apache-2.0
"""Ask a question using document KV restored from SSD."""

# Standard
import os

# Third Party
from vllm import SamplingParams

# First Party
from lmcache.v1.multiprocess.plugin_modules.matkv import Pool

# Local
from .client import CHUNK_SIZE, MODEL, documents, encode, engine, pool_path


def main() -> None:
    """Query the original documents and fail visibly if no KV was reused."""
    path = pool_path()
    docs = documents()
    if Pool.load(path, MODEL, CHUNK_SIZE).documents != docs:
        raise ValueError("Documents changed. Build a new pool in an empty directory")
    question = os.getenv(
        "MATKV_QUESTION", "Where does MatKV store the precomputed key-value vectors?"
    )
    ids = encode("Answer the question briefly using the reference text below.\n")
    for doc in docs:
        ids.extend(doc)
        ids.extend(encode("\n\n"))
    ids.extend(encode(f"Question: {question}\nAnswer:"))
    params = SamplingParams(
        max_tokens=64,
        temperature=0,
        extra_args={
            "kv_transfer_params": {
                "cached_token_stats": True,
            }
        },
    )
    with engine(len(ids) + 64) as llm:
        output = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        stats = output.kv_transfer_params["cached_token_stats"]
        hits = (
            stats["num_vllm_cached_tokens"] + stats["num_lmcache_extra_cached_tokens"]
        )
        print(f"reused_tokens={hits} prompt_tokens={len(ids)}")
        print(f"answer={output.outputs[0].text.strip()}")
        if not hits:
            raise RuntimeError("No MatKV hit. Check the server and chunk size")


if __name__ == "__main__":
    main()
