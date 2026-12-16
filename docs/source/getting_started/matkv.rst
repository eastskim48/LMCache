MatKV document reuse with vLLM
==============================

The example pairs MatKVConnector with MatKVScheduler on vLLM 0.27.1.
It enables GPU prefix caching and uses synchronous eager execution.
Use the same model and chunk size for the server and client.

.. code-block:: bash

   export MATKV_MODEL_PATH=/path/to/model
   export VLLM_ENABLE_V1_MULTIPROCESSING=0

Start ``examples/matkv/run_server.sh`` and run ``python -m examples.matkv.materialize``.
The example defaults to ``examples/matkv/kvcache/``. To use another SSD
directory, set ``MATKV_POOL`` to the same absolute path on the server and client.
The standalone server (``python -m lmcache.cli.matkv``) requires an explicit
path for SSD storage.

After materialization, restart the server and run ``python -m examples.matkv.example``.
The prepared SSD cache stays read-only.

MatKV reuses the vLLM GPU prefix first, extends it with LMCache, then loads
matching document chunks outside the prefix.
vLLM caches full GPU blocks and LMCache caches full chunks in CPU memory.
Only blocks and chunks entirely before the first non-prefix hit are eligible.
Runtime prefixes never enter the prepared document index.

Use ``MATKV_DOCUMENTS`` to select UTF-8 text files and ``MATKV_QUESTION``
to change the question. Each document needs one full chunk (256 tokens
by default). MatKV computes each distinct full chunk independently.
Partial tails stay in the prompt. Cross-context reuse can change the answer.
Protect the SSD directory like the source documents because its manifest
contains token IDs.
