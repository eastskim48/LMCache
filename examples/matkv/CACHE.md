# MatKV Cache Policy

## Materialization

MatKV splits each document into full chunks, and each distinct chunk goes through a single independent prefill starting at position zero. Documents `[A][X]` and `[B][X]` share the same KV for `X`, regardless of document order.

With 512-token chunks, a 560-token document contributes one chunk to PIC. The remaining 48 tokens stay in the prompt and are computed on a cache miss.

## Lookup Order

1. **vLLM (GPU)** reuses the longest exact prefix available on the GPU.
2. **LMCache** extends that prefix if it holds a longer exact match. The same KV can live in both GPU and CPU memory, so only the missing portion is loaded.
3. **Document cache (PIC)** reuses full precomputed chunks that match elsewhere in the prompt, even after a miss. MatKV skips any chunks that overlap the prefix.

vLLM then computes the remaining tokens, including the final prompt token needed to generate the answer.

## Examples

Each letter represents one full chunk. Assume each request starts with `[A]` cached as a prefix and `[C]` prepared as a standalone document.

| Prompt | Prefix hit | PIC hit | Computed | New prefix entries allowed |
| --- | --- | --- | --- | --- |
| `[B][D]` | None | None | B, D | Yes |
| `[A][B]` | A | None | B | Yes |
| `[C][D]` | C | None | D | Yes |
| `[A][B][C][D]` | A | C | B, D | Yes, up to B |

In `[C][D]`, the prepared document matches the exact prefix, so prefix reuse takes priority over PIC.

For a document prepared as `[A][X]`, a query starting with `[A][X]` hits the prefix cache for A and PIC for X, unless a longer exact prefix exists. The stored KV for X holds no context from A.

In `[A][B][C][D]`, C was computed without A and B. Reusing C can alter the KV computed for D, so both prefix caches can extend through B but must exclude C and D. The existing prefix A remains reusable.

## Cache Lifetime

The GPU prefix cache belongs to the vLLM engine, while the CPU prefix cache belongs to the LMCache server and can survive a vLLM restart. Both caches can evict entries, and runtime prefixes never enter the PIC index.

Materialization bypasses both prefix caches and PIC. The document KV persists on SSD across server restarts until you explicitly delete it. Given the same `MATKV_POOL`, model, and chunk size, LMCache rebuilds the PIC index from `manifest.json` and keeps the SSD cache read-only during serving.

To delete the document cache, stop the LMCache server and remove the entire `MATKV_POOL` directory.
