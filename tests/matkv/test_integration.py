# SPDX-License-Identifier: Apache-2.0
"""Exercise the example with a local single-GPU model when requested."""

# Future
from __future__ import annotations

# Standard
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

# Third Party
import pytest

# First Party
from tests.import_utils import lmcache_subprocess_env, repo_path

# Loading the example client initializes the tokenizer. Keep it in the GPU child.
if TYPE_CHECKING or __name__ == "__main__":
    # Third Party
    from vllm import LLM, SamplingParams
    import torch

    # First Party
    from examples.matkv.client import (
        CHUNK_SIZE,
        MODEL,
        TOKENIZER,
        documents,
        engine,
        pool_path,
    )
    from examples.matkv.materialize import store_chunks
    from lmcache.v1.multiprocess.plugin_modules.matkv import Pool

pytestmark = pytest.mark.skipif(
    not os.getenv("MATKV_MODEL_PATH"), reason="needs a local GPU model"
)


def _server_env(offset: int, pool: Path) -> dict[str, str]:
    env = lmcache_subprocess_env()
    env["MATKV_POOL"] = str(pool)
    env.update(
        MATKV_SERVER_PORT=str(28655 + offset),
        MATKV_SERVER_HTTP_PORT=str(28755 + offset),
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    return env


@contextmanager
def _server(env: dict[str, str]) -> Iterator[None]:
    """Run a dedicated server until the client finishes."""
    script = repo_path("examples", "matkv", "run_server.sh")
    port = env["MATKV_SERVER_HTTP_PORT"]
    process = subprocess.Popen([str(script)], env=env)
    try:
        for _ in range(240):
            if process.poll() is not None:
                pytest.fail("MatKV server exited during startup")
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/status", timeout=2
                ):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("MatKV server did not start")
        yield
    finally:
        process.terminate()
        process.wait(timeout=60)


def _probe(env: dict[str, str], name: str) -> None:
    """Keep CUDA and vLLM state local to a single client process."""
    subprocess.run(
        [sys.executable, "-m", "tests.matkv.test_integration", name],
        env=env,
        check=True,
        timeout=360,
    )


def _check_example(env: dict[str, str]) -> None:
    output = subprocess.check_output(
        [sys.executable, "-m", "examples.matkv.example"],
        env=env,
        text=True,
        timeout=360,
    )
    match = re.search(r"reused_tokens=(\d+)", output)
    assert match and int(match[1]) > 0, output
    assert "answer=" in output
    _probe(env, "policy")


def test_ssd_restart(tmp_path: Path) -> None:
    """Prepare once, restart, and reuse shifted chunks without changing SSD data."""
    env = _server_env(0, tmp_path)
    with _server(env):
        subprocess.run(
            [sys.executable, "-m", "examples.matkv.materialize"],
            env=env,
            check=True,
            timeout=360,
        )
        early = subprocess.run(
            [sys.executable, "-m", "examples.matkv.example"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert early.returncode != 0 and "Restart the server" in early.stderr
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert "manifest.json" in before
    assert list(tmp_path.glob("*.data"))
    with _server(env):
        _check_example(env)
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_forward_positions(tmp_path: Path) -> None:
    """Check actual forward positions during preparation and after SSD restore."""
    env = _server_env(2, tmp_path)
    with _server(env):
        _probe(env, "prepare")
    with _server(env):
        _probe(env, "positions")


def _l1_status() -> dict[str, int]:
    port = os.environ["MATKV_SERVER_HTTP_PORT"]
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/status", timeout=5
    ) as response:
        return json.load(response)["storage_manager"]["l1_manager"]


def _request(llm: LLM, ids: list[int], *, output_tokens: int = 1) -> tuple[int, int]:
    params = SamplingParams(
        max_tokens=output_tokens,
        ignore_eos=True,
        temperature=0,
        extra_args={"kv_transfer_params": {"cached_token_stats": True}},
    )
    output = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
    assert len(output.outputs[0].token_ids) == output_tokens
    deadline = time.monotonic() + 10
    while _l1_status()["write_locked_count"]:
        if time.monotonic() >= deadline:
            raise TimeoutError("MatKV L1 writes did not finish")
        time.sleep(0.005)
    stats = output.kv_transfer_params["cached_token_stats"]
    gpu = stats["num_vllm_cached_tokens"]
    extra = stats["num_lmcache_extra_cached_tokens"]
    assert 0 <= extra <= stats["num_lmcache_cached_tokens"] <= len(ids) - 1
    assert 0 <= gpu <= len(ids) - 1 - extra
    return gpu, extra


def _check_policy(llm: LLM, size: int) -> None:
    """Check prefix priority and isolation after the example has stored its docs."""
    doc = documents()[0][:size]
    a = list(range(5000, 5000 + size))
    b = list(range(7000, 7000 + size))
    gap = list(range(9000, 9000 + size))

    def check(label: str, ids: list[int], gpu: int, extra: int) -> None:
        hits = _request(llm, ids + [101])
        assert hits == (gpu, extra), (label, hits, gpu, extra)

    check("cold", a, 0, 0)
    check("repeat", a, size, 0)
    check("extend", a + b, size, 0)
    check("extended prefix", a + b, 2 * size, 0)
    check("shifted runtime chunk", [29] + a, 0, 0)
    mixed = a + gap + doc + [53] * size
    check("GPU prefix plus PIC", mixed, size, size)
    check("GPU stops before PIC", mixed, 2 * size, size)
    assert llm.reset_prefix_cache()
    check("CPU stops before PIC", mixed, 0, 3 * size)
    check("restored GPU prefix excludes PIC", mixed, 2 * size, size)
    check("prefix without PIC", a + gap, 2 * size, 0)

    # The first GPU block is shared with a longer LMCache prefix.
    assert llm.reset_prefix_cache()
    gap = [43] * size
    check("short GPU prefix", a[:16], 0, 0)
    check("GPU plus LMCache plus PIC", a + gap + doc, 16, 2 * size - 16)
    check("extend GPU before PIC", a + gap + doc, 2 * size, size)
    check("shared first chunk", a + b, size, size)
    check("full GPU prefix", a + b, 2 * size, 0)

    # The document matches both ways. Only an exact hit permits extension.
    check("document as prefix", doc + b, 0, size)
    check("prefix won over PIC", doc + b, 2 * size, 0)
    for _ in range(2):
        # Cross a block boundary during decoding as well as during prefill.
        assert _request(llm, [29] + doc + [101], output_tokens=18) == (0, size)
    check("shifted document", [29] + doc, 0, size)
    check("PIC repeat", [29] + doc, 0, size)


def record_positions(model: torch.nn.Module) -> None:
    """Attach a test probe to the worker model and collect real forward positions."""
    model.observed_positions = []
    model.observed_ids = []

    def capture(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        pos = kwargs["positions"] if "positions" in kwargs else args[1]
        ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        module.observed_positions.extend(pos.flatten().tolist())
        module.observed_ids.extend(ids.flatten().tolist())

    model.register_forward_pre_hook(capture, with_kwargs=True)


def take_positions(model: torch.nn.Module) -> tuple[list[int], list[int]]:
    """Return and clear the observed model input positions since the last call."""
    seen = model.observed_positions, model.observed_ids
    model.observed_positions = []
    model.observed_ids = []
    return seen


def _check_positions(llm: LLM, size: int, *, prepare: bool) -> None:
    """Check independent prefill, shared chunks and shifted reuse after restart."""
    llm.apply_model(record_positions)

    def run(ids: list[int], expected: list[int]) -> tuple[int, int]:
        gpu, extra = _request(llm, ids)
        seen, model_ids = llm.apply_model(take_positions)[0]
        assert seen == expected, (seen[:16], seen[-16:], expected[:16])
        assert model_ids == [ids[p] for p in expected]
        assert gpu + extra == len(ids) - len(expected)
        return gpu, extra

    a = list(range(3000, 3000 + size))
    b = list(range(8000, 8000 + size))
    h = [23] * 7
    q = [101]
    c = list(range(12000, 12000 + size))
    tail = [71] * 5
    if prepare:
        pool = Pool(pool_path(), MODEL, size, [a + b + tail, c + b])
        store_chunks(llm, pool)
        seen, model_ids = llm.apply_model(take_positions)[0]
        assert seen == list(range(size + 1)) * 3
        assert model_ids == [
            token for chunk in (a, b, c) for token in chunk + [TOKENIZER.eos_token_id]
        ]
        # A producer must recompute even a warm prefix.
        run(a + q, list(range(size + 1)))
        return

    # The exact prefix loaded from SSD becomes a GPU hit, but the PIC does not.
    assert run(a + b + q, [2 * size]) == (0, 2 * size)
    assert run(a + b + q, [2 * size]) == (size, size)
    run(c + b + q, [2 * size])
    run(a + b + tail + q, list(range(2 * size, 2 * size + len(tail) + 1)))
    run(h + a + b + q, [*range(7), 7 + 2 * size])
    run(a + h + b + q, [*range(size, size + 7), 2 * size + 7])
    run(
        h + a + h + b + q,
        [*range(7), *range(size + 7, size + 14), 2 * size + 14],
    )
    run(h + a + a + q, [*range(7), 2 * size + 7])
    run(h + [125] * size + q, list(range(size + 8)))
    run(h + a + b + q, [*range(7), 7 + 2 * size])
    run(a, [size - 1])
    run(h + b, [*range(7), size + 6])

    # GPU hits may straddle the start of a document. Never overwrite a shared
    # block. Recompute the rest of the overlapping chunk and reuse the next.
    header = [51] * 7
    warm = header + a[:9]
    assert run(warm + q, list(range(17))) == (0, 0)
    mixed = header + a + b + q
    assert run(mixed, [*range(16, size + 7), 2 * size + 7]) == (16, size)
    positions = [*range(size, size + 7), 2 * size + 7]
    assert run(mixed, positions) == (size, size)
    assert run(warm + q, [16]) == (16, 0)
    assert llm.reset_prefix_cache()
    assert run(mixed, positions) == (0, 2 * size)

    # With no remaining PIC hit, the recomputed suffix is safe to cache.
    header = [52] * 7
    warm = header + a[:9]
    assert run(warm + q, list(range(17))) == (0, 0)
    exact = header + a + q
    assert run(exact, list(range(16, len(exact)))) == (16, 0)
    assert run(exact, list(range(size, len(exact)))) == (size, 0)
    assert llm.reset_prefix_cache()
    # Resetting GPU blocks preserves the newly stored CPU prefix.
    assert run(header + a + b + q, positions) == (0, 2 * size)

    # A partial CPU chunk can contain full GPU blocks. Stop at the first
    # PIC, even with another full gap before a second PIC.
    prefix = [61] * (size + 23)
    mixed = prefix + a + [62] * size + b + q
    suffix = [*range(2 * size + 23, 3 * size + 23), 4 * size + 23]
    assert run(mixed, [*range(size + 23), *suffix]) == (0, 2 * size)
    assert run(mixed, [*range(size + 16, size + 23), *suffix]) == (size + 16, 2 * size)
    assert llm.reset_prefix_cache()
    assert run(mixed, [*range(size, size + 23), *suffix]) == (0, 3 * size)


if __name__ == "__main__":
    prepare = sys.argv[1] == "prepare"
    role = "kv_producer" if prepare else "kv_both"
    with engine(4 * CHUNK_SIZE + 64, kv_role=role) as llm:
        if sys.argv[1] == "policy":
            _check_policy(llm, CHUNK_SIZE)
        else:
            _check_positions(llm, CHUNK_SIZE, prepare=prepare)
    # Overlap filtering can discard every prefetched PIC match.
    l1 = _l1_status()
    assert l1["read_locked_count"] == l1["write_locked_count"] == 0, l1
