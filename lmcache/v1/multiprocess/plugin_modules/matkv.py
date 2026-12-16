# SPDX-License-Identifier: Apache-2.0
"""Opt-in MatKV document reuse and runtime prefix isolation."""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import json

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.base import L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.cache_control.key_resolver import resolve_object_keys
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.modules.blend.matcher import BlendTokenRangeMatcher
from lmcache.v1.multiprocess.modules.blend.module import BlendModule
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler

logger = init_logger(__name__)


def register_prepared_storage() -> None:
    """Register the read-only adapter and L1 policy once before CLI parsing.

    Raises:
        ValueError: A MatKV registration already exists in this process.
    """
    register_l2_adapter_type("matkv", PreparedConfig)
    register_l2_adapter_factory("matkv", _adapter)
    register_store_policy("matkv_prefix_l1", PrefixStorePolicy)


def _adapter(
    config: L2AdapterConfigBase, l1_memory_desc: L1MemoryDesc | None = None
) -> "PreparedAdapter":
    """Create a read-only adapter without an SSD eviction controller."""
    if not isinstance(config, PreparedConfig) or config.eviction_config is not None:
        raise ValueError("Expected prepared FS pool without eviction")
    return PreparedAdapter(config)


@dataclass(frozen=True)
class Pool:
    """Bind one model and chunk size to ordered document token sequences."""

    path: Path
    model: str
    chunk_size: int
    documents: list[list[int]]

    def chunks(self) -> Iterator[tuple[list[int], ObjectKey]]:
        """Yield each distinct full chunk and its standalone SSD key in input order.

        Raises:
            ValueError: A document has no complete chunk or the pool is empty.
        """
        if (
            self.chunk_size <= 0
            or not self.documents
            or any(len(doc) < self.chunk_size for doc in self.documents)
        ):
            raise ValueError("Each document needs at least one full chunk")
        hasher = TokenHasher(chunk_size=self.chunk_size)
        seen: set[bytes] = set()
        for doc in self.documents:
            for start in range(0, len(doc) - self.chunk_size + 1, self.chunk_size):
                chunk = doc[start : start + self.chunk_size]
                # Reset the prefix hash at every prefill boundary.
                keys, _ = resolve_object_keys(hasher, self.model, 1, chunk, "")
                key = keys[0]
                if key.chunk_hash not in seen:
                    seen.add(key.chunk_hash)
                    yield chunk, key

    def files(self) -> set[str]:
        """Return the SSD filenames for the independent full chunks."""
        return {encode_fs_filename(key) for _, key in self.chunks()}

    def publish(self) -> None:
        """Publish a complete pool once. Reject missing, empty or uneven chunks."""
        size = self._chunk_bytes()
        metadata = dict(
            model=self.model,
            chunk_size=self.chunk_size,
            documents=self.documents,
            chunk_bytes=size,
        )
        # Link only a complete manifest, without replacing a previous publication.
        pending = self.path / "manifest.pending"
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream)
        (self.path / "manifest.json").hardlink_to(pending)
        pending.unlink()

    @classmethod
    def load(cls, path: Path, model: str, chunk_size: int) -> "Pool":
        """Read a manifest from path. Reject mismatched model, size or inventory."""
        data = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if (data["model"], data["chunk_size"]) != (model, chunk_size):
            raise ValueError("Different model or chunk size. Use the original settings")
        pool = cls(path, model, chunk_size, data["documents"])
        if pool._chunk_bytes() != data["chunk_bytes"]:
            raise ValueError("SSD inventory has changed chunk sizes")
        return pool

    def restore(self, matcher: BlendTokenRangeMatcher) -> int:
        """Index each chunk at position zero. Fail on partial registration."""
        count = 0
        for chunk, key in self.chunks():
            if matcher.on_new_token_hashes(chunk, [key.chunk_hash]) != 1:
                raise RuntimeError("Incomplete MatKV fingerprint registration")
            count += 1
        return count

    def _chunk_bytes(self) -> int:
        """Verify exact key coverage and uniform nonzero payload size."""
        files = {p.name: p.stat().st_size for p in self.path.glob("*.data")}
        if (
            files.keys() != self.files()
            or len(set(files.values())) != 1
            or 0 in files.values()
        ):
            raise ValueError("Incomplete or inconsistent SSD inventory")
        return next(iter(files.values()))


class PrefixStorePolicy(DefaultStorePolicy):
    """Keep runtime prefixes in L1 while serving a prepared SSD pool."""

    def select_store_targets(
        self, keys: list[ObjectKey], adapters: list[L2AdapterDescriptor]
    ) -> dict[int, list[ObjectKey]]:
        """Return no L2 write targets for the document-only SSD configuration."""
        return {}


class PreparedConfig(FSL2AdapterConfig):
    """Select the read-only adapter using the standard FS configuration."""


class PreparedAdapter(FSL2Adapter):
    """Keep the original files immutable across queries and server restarts."""

    def report_status(self) -> dict[str, object]:
        """Identify the restored tier to clients before loading the model."""
        return {**super().report_status(), "prepared_read_only": True}

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Reject attempted SSD writes."""
        raise PermissionError("Cannot overwrite prepared KV")

    def delete(self, keys: list[ObjectKey]) -> None:
        """Reject attempts to delete persistent chunks."""
        raise PermissionError("Cannot delete prepared KV")


class PreparedBlend(BlendModule):
    """Restore document fingerprints before accepting the first request."""

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> "PreparedBlend":
        """Restore a valid pool for serving without segmented prefixes."""
        if build_ctx.mp_config.enable_segmented_prefix:
            raise ValueError(
                "MatKV does not support segmented prefixes. "
                "Remove --enable-segmented-prefix."
            )
        config = build_ctx.config_for(cls)
        pool = Pool.load(
            Path(config["pool"]), config["model"], build_ctx.mp_config.chunk_size
        )
        module = super().create(build_ctx)
        if not isinstance(module, cls):
            raise ValueError("MatKV restore requires the blend engine")
        count = pool.restore(module._token_range_matcher)
        logger.info("Restored %d MatKV chunks from %s", count, pool.path)
        return module

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> tuple[bytes, bool]:
        """Store runtime prefixes in L1 without adding them to the PIC index."""
        return self._transfer_module.store(
            key, instance_id, gpu_block_ids, event_ipc_handle
        )
