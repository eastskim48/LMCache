# SPDX-License-Identifier: Apache-2.0
"""Launch the local MatKV server with python -m lmcache.cli.matkv."""

# Standard
from pathlib import Path
import json
import os
import sys

# First Party
from lmcache.cli.main import main
from lmcache.v1.multiprocess.plugin_modules import matkv


def _storage_args(path: Path) -> list[str]:
    """Select SSD preparation or serving. Reject incomplete pools."""
    path.mkdir(parents=True, exist_ok=True)
    restore = (path / "manifest.json").is_file()
    if not restore and any(path.iterdir()):
        raise ValueError("Incomplete pool. Use an empty directory for a new build")
    adapter = dict(
        type="matkv" if restore else "fs",
        base_path=str(path),
        use_odirect=True,
        persist_enabled=True,
    )
    args = ["--l2-adapter", json.dumps(adapter)]
    if not restore:
        return args
    matkv.register_prepared_storage()
    args.extend(["--l2-store-policy", "matkv_prefix_l1"])
    config = {
        "pool": str(path),
        "model": os.getenv("MATKV_MODEL_PATH", "meta-llama/Llama-3.1-8B-Instruct"),
    }
    spec = {"module_path": matkv.__name__, "config": config}
    return [*args, "--server-module", json.dumps(spec)]


if __name__ == "__main__":
    pool = os.getenv("MATKV_POOL")
    if not pool:
        raise SystemExit("Set MATKV_POOL to an SSD cache directory")
    main(
        [
            "server",
            "--host",
            "127.0.0.1",
            "--port",
            os.getenv("MATKV_SERVER_PORT", "6555"),
            "--http-host",
            "127.0.0.1",
            "--http-port",
            os.getenv("MATKV_SERVER_HTTP_PORT", "7555"),
            "--chunk-size",
            os.getenv("MATKV_CHUNK_SIZE", "256"),
            "--l1-size-gb",
            "2",
            "--eviction-policy",
            "LRU",
            "--engine-type",
            "blend",
            "--supported-transfer-mode",
            "lmcache_driven",
            "--disable-observability",
            *sys.argv[1:],
            *_storage_args(Path(pool).resolve()),
        ]
    )
