# MatKV with vLLM

MatKV allows vLLM to reuse a document's KV cache across prompts, even when the document appears at different positions. This example uses [example.txt](example.txt), which contains the abstract from the [MatKV paper](https://arxiv.org/abs/2512.22195v1).

## Installation

Install LMCache in your vLLM environment:

```bash
python -m pip install -r requirements/build.txt && python -m pip install -e . --no-build-isolation
```

## Quick Start

The [vLLM client](client.py) pairs `MatKVConnector` with `MatKVScheduler` and enables `enable_prefix_caching=True`.

Start the LMCache server. If you already have a cache built for the same model and documents, you can skip ahead to [Query](#query).

```bash
examples/matkv/run_server.sh
```

### Materialize KV

MatKV computes each distinct full chunk independently and saves its KV to an empty SSD directory. Any partial tail remains in the query and is excluded from the document cache.

```bash
python -m examples.matkv.materialize
```

Once materialization finishes, restart the server to load the document index.

### Query

```bash
python -m examples.matkv.example
```

A positive `reused_tokens` count indicates a cache hit. Try changing the question to see the same cache get reused:

```bash
MATKV_QUESTION="What two inference metrics did MatKV reduce by half?" \
  python -m examples.matkv.example
```

## Cache Policy

MatKV reuses the GPU prefix first, extends it with LMCache, and then loads any matching document chunks found outside that prefix.

- **Prefix cache** — A cache miss or prefix-only hit can add new GPU blocks and full LMCache chunks to CPU memory.
- **Document cache (PIC)** — LMCache keeps the prepared SSD cache read-only during serving. Both caches can store new prefix entries only up to the start of the first non-prefix hit.

See [CACHE.md](CACHE.md) for lookup and storage examples.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MATKV_MODEL_PATH` | `meta-llama/Llama-3.1-8B-Instruct` | Model ID or local path. |
| `MATKV_DOCUMENTS` | [example.txt](example.txt) | Directory of UTF-8 `.txt` files, read in filename order. |
| `MATKV_POOL` | `examples/matkv/kvcache/` | SSD cache directory. |
| `MATKV_CHUNK_SIZE` | `256` | Number of tokens per chunk. Each document needs at least one full chunk. |

Make sure the server and client share the same model, cache path, and chunk size. You will need to rebuild caches whenever the model, tokenizer, documents, KV format, or chunk size changes. The cache manifest stores the document token IDs.

## Testing

```bash
python -m pytest -q tests/matkv
```

Set `MATKV_MODEL_PATH` to include the GPU tests.
