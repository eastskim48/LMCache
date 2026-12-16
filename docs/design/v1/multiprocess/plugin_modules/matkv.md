# MatKV Server Module

MatKV lets vLLM reuse precomputed document KV at different positions in a
prompt. The LMCache server keeps the document cache (PIC) on SSD and stores
runtime prefixes in CPU memory (L1).

## Materialization and Restart

The MatKV launcher selects the server configuration from the contents of
`MATKV_POOL`.

| SSD directory | Server behavior |
| --- | --- |
| Missing or empty | Start the built-in Blend module with a writable filesystem adapter. |
| Contains `manifest.json` | Validate the pool and load `PreparedBlend` with a read-only adapter. |
| Nonempty without `manifest.json` | Reject the incomplete build. |

MatKV splits each document into full chunks and skips its partial tail.
`kv_producer` computes each distinct chunk once, starting at position zero.
Its SSD key depends only on that chunk's tokens for a given model and pool.
`Pool.publish()` records the model, chunk size, complete document token IDs,
and chunk byte size in `manifest.json`.

On restart, `Pool.load()` checks the model, chunk size, filenames, and file
sizes. `PreparedBlend` rebuilds the PIC index from the token IDs and loads
KV from SSD on demand. `PreparedAdapter` rejects writes and deletions during
serving. The document KV persists until the pool is explicitly deleted.

## Serving

With `kv_both`, MatKV reuses the vLLM GPU prefix first, extends it with
LMCache, then matches document chunks outside the prefix. A prepared
chunk at the start of a prompt can itself be an exact prefix hit. Independent
chunks do not form a longer exact prefix. MatKV does not support segmented
prefixes. Leave `--enable-segmented-prefix` unset when serving a prepared pool.

vLLM caches complete GPU blocks and LMCache stores full chunks in L1.
The first PIC hit limits both to the preceding exact prefix. A block or
chunk that overlaps the hit is excluded. Later tokens can depend on the
reused KV, even when recomputed. Without a PIC hit, normal prefix caching
applies. Runtime stores leave the PIC index and SSD files unchanged.

See [MatKV with vLLM](../../../../../examples/matkv/README.md) for setup and
[Cache Policy](../../../../../examples/matkv/CACHE.md) for examples and cache lifetime.
