# SPDX-License-Identifier: Apache-2.0
"""Shared vLLM setup and independent document tokenization."""

# Standard
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import json
import os
import urllib.request

# Third Party
from transformers import AutoTokenizer
from vllm import LLM

MODEL = os.getenv("MATKV_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct")
CHUNK_SIZE = int(os.getenv("MATKV_CHUNK_SIZE", "256"))
TOKENIZER = AutoTokenizer.from_pretrained(MODEL)


def encode(text: str) -> list[int]:
    """Encode text without adding document-specific BOS or EOS tokens."""
    return TOKENIZER.encode(text, add_special_tokens=False)


def documents() -> list[list[int]]:
    """Tokenize the example or the configured directory's UTF-8 documents."""
    custom_directory = os.getenv("MATKV_DOCUMENTS")
    if custom_directory is None:
        source = Path(__file__).with_name("example.txt")
        paths = [source]
    else:
        source = Path(custom_directory)
        paths = sorted(source.glob("*.txt"))
    docs = [encode(path.read_text(encoding="utf-8")) for path in paths]
    if not docs or any(len(doc) < CHUNK_SIZE for doc in docs):
        raise ValueError(
            f"Provide .txt documents of at least {CHUNK_SIZE} tokens at {source}"
        )
    return docs


def pool_path() -> Path:
    """Resolve the SSD cache directory for this example."""
    return Path(
        os.getenv("MATKV_POOL") or Path(__file__).with_name("kvcache")
    ).resolve()


def _server_status() -> dict[str, Any]:
    port = int(os.getenv("MATKV_SERVER_HTTP_PORT", "7555"))
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/status", timeout=10
    ) as response:
        return json.load(response)


def _check_server() -> None:
    """Reject inconsistent pool settings before a request can store any KV."""
    status = _server_status()
    if status["chunk_size"] != CHUNK_SIZE:
        raise ValueError("Set the same MATKV_CHUNK_SIZE on the server and client")
    adapters = status["storage_manager"]["l2_adapters"]
    path = pool_path()
    if [a.get("base_path") for a in adapters] != [str(path)]:
        raise ValueError("Set the same MATKV_POOL on the server and client")
    if (path / "manifest.json").exists() != adapters[0].get(
        "prepared_read_only", False
    ):
        raise ValueError("Restart the server to use the prepared SSD pool")


@contextmanager
def engine(limit: int, *, kv_role: str = "kv_both") -> Iterator[LLM]:
    """Start a single-GPU MatKV engine sized for the entire prompt and output."""
    _check_server()
    llm = LLM(
        model=MODEL,
        max_model_len=limit,
        gpu_memory_utilization=float(os.getenv("MATKV_GPU_MEMORY_UTILIZATION", "0.5")),
        block_size=16,
        max_num_seqs=1,
        max_num_batched_tokens=limit,
        enable_prefix_caching=True,
        enforce_eager=True,
        async_scheduling=False,
        scheduler_cls="lmcache.integration.vllm.matkv_scheduler.MatKVScheduler",
        kv_transfer_config={
            "kv_connector": "MatKVConnector",
            "kv_role": kv_role,
            "kv_connector_module_path": "lmcache.integration.vllm.matkv_connector",
            "kv_connector_extra_config": {
                "lmcache.mp.host": "grpc://127.0.0.1",
                "lmcache.mp.port": int(os.environ.get("MATKV_SERVER_PORT", "6555")),
            },
        },
    )
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()
