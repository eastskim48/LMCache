# SPDX-License-Identifier: Apache-2.0
"""Test MatKV pool integrity, server startup and prefix isolation."""

# Standard
from pathlib import Path
from unittest.mock import MagicMock
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.multiprocess.cache_control.key_resolver import resolve_object_keys
from lmcache.v1.multiprocess.config import CoordinatorConfig, MPServerConfig
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext, discover_modules
from lmcache.v1.multiprocess.ext_server_module import (
    ExtServerModuleSpec,
    load_server_module_classes,
)
from lmcache.v1.multiprocess.modules.blend.matcher import BlendTokenRangeMatcher
from lmcache.v1.multiprocess.plugin_modules.matkv import (
    Pool,
    PrefixStorePolicy,
    PreparedBlend,
    PreparedConfig,
)
from tests.import_utils import lmcache_subprocess_env, repo_path


@pytest.fixture
def prepared(tmp_path: Path) -> Pool:
    """Build a tiny single-group pool with a repeated prefix and partial tail."""
    pool = Pool(tmp_path, "test-model", 4, [[1, 2, 3, 4, 5], list(range(1, 9))])
    assert len(pool.files()) == 2
    for name in pool.files():
        (tmp_path / name).write_bytes(b"data")
    pool.publish()
    return pool


def test_restore_shifted(prepared: Pool) -> None:
    """Shift both chunks behind a new header without indexing the partial tail."""
    pool = Pool.load(prepared.path, prepared.model, 4)
    matcher = BlendTokenRangeMatcher(4)
    assert pool.restore(matcher) == 2
    matches = matcher.match_sub_sequence([19, *range(1, 9), 99])
    assert [(m.old_st, m.cur_st) for m in matches] == [(0, 1), (0, 5)]
    assert pool.documents == prepared.documents


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_chunk(tmp_path: Path, reverse: bool) -> None:
    """The same chunk under two prefixes has one standalone key and position."""
    a, b, x = [1] * 4, [2] * 4, [3] * 4
    docs = [a + x + [8, 8], b + x + [9, 9]]
    if reverse:
        docs.reverse()
    pool = Pool(tmp_path, "model", 4, docs)
    hasher = TokenHasher(4)
    keys = [resolve_object_keys(hasher, "model", 1, t, "")[0][0] for t in (a, b, x)]
    assert pool.files() == {encode_fs_filename(k) for k in keys}
    assert len(list(pool.chunks())) == 3
    matcher = BlendTokenRangeMatcher(4)
    assert pool.restore(matcher) == 3
    for prefix in (a, b):
        matches = matcher.match_sub_sequence([10] + prefix + x + [11])
        assert len(matches) == 2
        assert matches[1].hash == keys[2].chunk_hash
        assert (matches[1].old_st, matches[1].cur_st) == (0, 5)
    assert not matcher.match_sub_sequence([8, 8, 9, 9])


def test_reject_document_prefix_keys(prepared: Pool) -> None:
    """Reject a legacy multi-chunk pool even if its file count and sizes match."""
    doc = prepared.documents[1]
    hasher = TokenHasher(4)
    legacy, _ = resolve_object_keys(hasher, prepared.model, 1, doc, "")
    for file in prepared.path.glob("*.data"):
        file.unlink()
    for key in legacy:
        (prepared.path / encode_fs_filename(key)).write_bytes(b"data")
    with pytest.raises(ValueError, match="inventory"):
        Pool.load(prepared.path, prepared.model, 4)


@pytest.mark.parametrize("model,size", [("other", 4), ("test-model", 8)])
def test_wrong_settings(prepared: Pool, model: str, size: int) -> None:
    """Reject a pool built with a different model or chunk size."""
    with pytest.raises(ValueError, match="model or chunk size"):
        Pool.load(prepared.path, model, size)


def test_truncated_chunk(prepared: Pool) -> None:
    """Reject a chunk whose size differs from the manifest."""
    next(prepared.path.glob("*.data")).write_bytes(b"x")
    with pytest.raises(ValueError, match="inventory"):
        Pool.load(prepared.path, prepared.model, 4)


def test_no_overwrite(prepared: Pool) -> None:
    """Protect an existing manifest from a second publish."""
    with pytest.raises(FileExistsError):
        prepared.publish()


def test_incomplete_build(tmp_path: Path) -> None:
    """Do not publish a manifest when chunks are missing."""
    with pytest.raises(ValueError, match="inventory"):
        Pool(tmp_path, "test", 4, [[1, 2, 3, 4]]).publish()
    assert not (tmp_path / "manifest.json").exists()


def test_too_short(tmp_path: Path) -> None:
    """Require at least one complete chunk."""
    with pytest.raises(ValueError, match="full chunk"):
        Pool(tmp_path, "test", 4, [[1, 2]]).files()


def test_prefix_stays_in_l1(tmp_path: Path) -> None:
    """A committed prefix is neither copied to SSD nor deleted from RAM."""
    keys, _ = resolve_object_keys(TokenHasher(4), "model", 1, [1, 2, 3, 4], "")
    ssd = L2AdapterDescriptor(0, PreparedConfig(str(tmp_path)))
    policy = PrefixStorePolicy([])
    assert policy.select_store_targets(keys, [ssd]) == {}
    assert policy.select_l1_deletions(keys, ssd) == []


def test_reject_segmented_prefix(prepared: Pool) -> None:
    """Reject segmented prefix at startup even with a valid SSD pool."""
    config = MPServerConfig(
        engine_type="blend",
        chunk_size=prepared.chunk_size,
        enable_segmented_prefix=True,
    )
    ctx = ModuleBuildContext(
        MagicMock(),
        config,
        CoordinatorConfig(),
        {PreparedBlend: {"pool": str(prepared.path), "model": prepared.model}},
    )
    with pytest.raises(ValueError, match="MatKV does not support segmented prefix"):
        PreparedBlend.create(ctx)


def test_matkv_is_opt_in() -> None:
    """Only an explicit module spec replaces the built-in Blend implementation."""
    assert PreparedBlend not in discover_modules()
    spec = ExtServerModuleSpec("lmcache.v1.multiprocess.plugin_modules.matkv")
    assert load_server_module_classes([spec]) == [(PreparedBlend, {})]


def _pool_env(pool: str | None) -> dict[str, str]:
    env = lmcache_subprocess_env()
    if pool is None:
        env.pop("MATKV_POOL", None)
    else:
        env["MATKV_POOL"] = pool
    return env


@pytest.mark.parametrize(
    "pool,error", [(None, "MATKV_POOL"), ("", "MATKV_POOL"), (".", "Incomplete pool")]
)
def test_cli_requires_ssd_pool(tmp_path: Path, pool: str | None, error: str) -> None:
    """Reject a missing SSD directory setting or an unfinished build."""
    (tmp_path / "partial.data").write_bytes(b"partial")
    result = subprocess.run(
        [sys.executable, "-m", "lmcache.cli.matkv"],
        cwd=tmp_path,
        env=_pool_env(pool),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode != 0 and error in result.stderr


@pytest.mark.parametrize("pool", [None, "", "custom-cache"])
def test_example_server_pool(pool: str | None) -> None:
    """The launcher defaults to its own cache directory and passes overrides."""
    script = repo_path("examples", "matkv", "run_server.sh")
    result = subprocess.run(
        [
            "bash",
            "-c",
            'exec() { printf "%s" "${MATKV_POOL-unset}"; }; source "$1"',
            "test",
            str(script),
        ],
        cwd="/",
        env=_pool_env(pool),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert result.stdout == (pool or str(script.with_name("kvcache")))
