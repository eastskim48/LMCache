# SPDX-License-Identifier: Apache-2.0
"""MatKV document reuse for LMCache's multiprocess blend server."""

# Standard
from dataclasses import dataclass, replace
from typing import Any
import time

# Third Party
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus
import torch

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestState,
)
from lmcache.integration.vllm.matkv_lookup import (
    MatKVLookupPlan,
    build_matkv_lookup_plan,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import DEFAULT_MQ_TIMEOUT
from lmcache.v1.common.custom_types import (
    CBMatchResult,
    CBUnifiedLookupResult,
    IPCCacheServerKey,
)
from lmcache.v1.platform import resolve_kv_wrapper_factory
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
from lmcache.v1.transport.futures import DeviceMessagingFuture, MessagingFuture

_MATKV_1D_ROPE_MODEL_TYPES = frozenset({"llama", "qwen3_moe"})


def _validate_matkv_1d_rope(
    hf_config: Any,
    head_size: int,
) -> dict[str, Any]:
    """Validate and return a model's MatKV-compatible 1D RoPE parameters."""
    model_type = getattr(hf_config, "model_type", None)
    if model_type not in _MATKV_1D_ROPE_MODEL_TYPES:
        supported = ", ".join(sorted(_MATKV_1D_ROPE_MODEL_TYPES))
        raise ValueError(
            "MatKV requires a validated 1D RoPE model; "
            f"got model_type={model_type!r}. Validated model types: {supported}"
        )

    rope_parameters = getattr(hf_config, "rope_parameters", None)
    if not isinstance(rope_parameters, dict):
        raise ValueError("MatKV requires dictionary-valued rope_parameters")
    if "mrope_section" in rope_parameters:
        raise ValueError("MatKV does not support multi-dimensional RoPE")

    rotary_dim = rope_parameters.get("rope_dim")
    if rotary_dim is None:
        rotary_dim = int(head_size * rope_parameters.get("partial_rotary_factor", 1.0))
    if rotary_dim != head_size:
        raise ValueError(
            "MatKV currently requires full-head RoPE; "
            f"got rotary_dim={rotary_dim}, head_size={head_size}"
        )
    return rope_parameters


@dataclass
class _Lookup:
    key: IPCCacheServerKey
    deadline: float
    future: MessagingFuture[CBUnifiedLookupResult | None]


@dataclass
class _Reuse:
    key: IPCCacheServerKey
    plan: MatKVLookupPlan
    result: CBUnifiedLookupResult
    offload_limit: int | None
    submitted: bool = False


@dataclass
class _Transfer:
    key: IPCCacheServerKey
    matches: tuple[CBMatchResult, ...]
    blocks: tuple[list[int], ...]


class _MatKVMetadata(LMCacheMPConnectorMetadata):
    """Keep ordinary MP stores and prefix loads alongside blend transfers."""

    def __init__(self, base: LMCacheMPConnectorMetadata) -> None:
        super().__init__()
        self.requests = base.requests
        self.q_requests = base.q_requests
        self.need_flush_before_forward = base.need_flush_before_forward
        self.delay_free_req_ids = base.delay_free_req_ids
        self.transfers: list[_Transfer] = []


class MatKVConnector(LMCacheMPConnector):
    """Keep CacheBlend hits at original request positions and skip their forward."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        self._registered_rope = False
        scheduler = vllm_config.scheduler_config
        if (
            scheduler.scheduler_cls
            != "lmcache.integration.vllm.matkv_scheduler.MatKVScheduler"
        ):
            raise ValueError("MatKVConnector requires the MatKVScheduler class path")
        super().__init__(vllm_config, role, kv_cache_config)
        if (
            vllm_config.parallel_config.world_size != 1
            or vllm_config.scheduler_config.async_scheduling
            or vllm_config.speculative_config is not None
            or self.lazy_offload
        ):
            raise ValueError(
                "MatKV requires synchronous single-GPU execution without "
                "speculation or lazy offload"
            )
        self._pending: dict[str, _Lookup] = {}
        self._reuse: dict[str, _Reuse] = {}
        self._timeout = float(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "lmcache.mp.mq_timeout", DEFAULT_MQ_TIMEOUT
            )
        )
        if (
            role == KVConnectorRole.SCHEDULER
            and len(self.scheduler_adapter.req_clients) != 1
        ):
            raise ValueError("MatKV requires one blend server")

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Register KV storage and retain the rotary table until shutdown."""
        super().register_kv_caches(kv_caches)
        model = self._vllm_config.model_config
        head = model.get_head_size()
        params = _validate_matkv_1d_rope(model.hf_config, head)
        rope = get_rope(
            head_size=head,
            max_position=model.max_model_len,
            is_neox_style=True,
            rope_parameters=params,
            dtype=model.dtype,
        )
        self._device = next(iter(kv_caches.values())).device
        self._rope = rope.cos_sin_cache.to(self._device)
        if not self._defer_kv_registration:
            self._register_rope()

    def on_kv_cache_ready(self) -> None:
        """Export the rotary table after deferred GPU registration on newer vLLM."""
        super().on_kv_cache_ready()
        self._register_rope()

    def on_new_request(self, request: Request) -> None:
        """Defer lookup until admission and compute preparation prompts in full."""
        if not self._kv_transfer_config.is_kv_consumer:
            request.skip_reading_prefix_cache = True

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Poll the full input, reporting only the genuine prefix to vLLM.

        Args:
            request: vLLM request to look up.
            num_computed_tokens: Local prefix length (zero with APC off).
        Returns:
            Pending status or additional prefix length and async load flag.
        Raises:
            TimeoutError: The blend lookup failed to resolve in time.
        """
        rid = request.request_id
        previous_tracker = self.request_trackers.get(rid)
        tracker = self._get_or_create_request_tracker(request)
        if tracker.state == LMCacheMPRequestState.READY:
            raise RuntimeError("Cannot skip tokens after a failed prefix load")
        if (
            request.status == RequestStatus.PREEMPTED
            and previous_tracker is not tracker
        ):
            self._reuse.pop(rid, None)
        if not self._kv_transfer_config.is_kv_consumer:
            return 0, False
        adapter = self.scheduler_adapter
        previous = self._reuse.get(rid)
        if previous is None:
            client = next(iter(adapter.req_clients.values()))
            lookup = self._pending.get(rid)
            if lookup is None:
                key = IPCCacheServerKey(
                    model_name=adapter.model_name,
                    world_size=adapter.world_size,
                    worker_id=None,
                    token_bytes=tracker.packed_token_ids(),
                    start=0,
                    end=len(request.all_token_ids),
                    request_id=rid,
                    cache_salt=tracker.cache_salt,
                    request_configs=tracker.request_configs,
                )
                self._pending[rid] = _Lookup(
                    key,
                    time.monotonic() + self._timeout,
                    client.cb_unified_lookup(key, adapter.tp_size),
                )
                return None, True
            if time.monotonic() >= lookup.deadline:
                raise TimeoutError(f"MatKV lookup timed out for {rid}")
            if not lookup.future.query():
                return None, True
            result = lookup.future.result(timeout=0)
            if result is None:
                lookup.future = client.cb_unified_lookup(lookup.key, adapter.tp_size)
                return None, True
            del self._pending[rid]
            key, limit = lookup.key, tracker.max_offload_tokens
        else:
            # Admission retries can see a different GPU hit for the same lookup.
            key, result, limit = previous.key, previous.result, previous.offload_limit
        plan = build_matkv_lookup_plan(
            result, key.end, adapter.lmcache_tokens_per_chunk, num_computed_tokens
        )
        self._reuse[rid] = _Reuse(key, plan, result, limit)
        # The MP tracker skips local blocks during load and releases their locks.
        tracker.num_vllm_hit_tokens = num_computed_tokens
        tracker.num_stored_tokens = tracker.num_lmcache_hit_tokens = (
            result.prefix_coverage_tokens
        )
        tracker.max_offload_tokens = plan.prefix_store_limit(limit)
        extra = plan.prefix_tokens - num_computed_tokens
        return extra, extra > 0

    def first_pic_start(self, request_id: str) -> int | None:
        """Return the first PIC token position for request_id, or None on a miss."""
        reuse = self._reuse.get(request_id)
        return reuse.plan.prefix_store_limit() if reuse else None

    def next_span(self, request_id: str, cursor: int, budget: int) -> tuple[int, int]:
        """Return the absolute start and token count of the next model input.

        Args:
            request_id: Active request.
            cursor: First unprocessed position.
            budget: Tokens already allocated by vLLM for this step.
        Returns:
            The first remaining gap, or the original step for storage and decode.
        """
        reuse = self._reuse.get(request_id)
        if reuse and reuse.plan.segments:
            for start, end in reuse.plan.gaps:
                if end > cursor:
                    first = max(start, cursor)
                    return first, min(end - first, budget)
        return cursor, budget

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> _MatKVMetadata:
        """Include shifted transfers once all blocks covering the matches exist."""
        meta = _MatKVMetadata(super().build_connector_meta(scheduler_output))
        for rid in scheduler_output.num_scheduled_tokens:
            reuse = self._reuse.get(rid)
            if not reuse or not reuse.plan.segments or reuse.submitted:
                continue
            allocated = self.request_trackers[rid].allocated_block_ids
            blocks = tuple(list(allocated[i]) for i in range(len(allocated)))
            end = reuse.plan.segments[-1].cur_ed
            if not blocks or any(
                len(group) * size < end
                for group, size in zip(
                    blocks, self._group_tokens_per_block, strict=True
                )
            ):
                raise RuntimeError(
                    "MatKV needs all destination blocks. Set max_num_seqs=1 and "
                    "max_num_batched_tokens >= max_model_len"
                )
            meta.transfers.append(_Transfer(reuse.key, reuse.plan.segments, blocks))
            reuse.submitted = True
        return meta

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        """Order all matched writes before the model reads any KV for this step.

        Raises:
            RuntimeError: The worker cannot establish a complete, ordered copy.
        """
        super().start_load_kv(forward_context, **kwargs)
        meta = self._get_connector_metadata()
        if not isinstance(meta, _MatKVMetadata):
            raise RuntimeError("MatKV transfer metadata missing")
        worker = self.worker_adapter
        for op in meta.transfers:
            backend = get_event_ipc_backend(self._device)
            event = worker.create_recorded_event()
            if event is None:
                raise RuntimeError("MatKV requires healthy LMCache-driven GPU transfer")
            key = replace(op.key, worker_id=worker.worker_id)
            pending = worker.req_client.cb_retrieve_pre_computed(
                key,
                list(op.matches),
                list(op.blocks),
                worker.instance_id,
                backend.export_event(event, self._device),
            )
            ok = DeviceMessagingFuture.FromMessagingFuture(
                pending, self._device, backend
            ).wait_on_stream(
                torch.cuda.current_stream(self._device), timeout=self._timeout
            )
            if not ok:
                raise RuntimeError(
                    f"Incomplete CacheBlend transfer for {key.request_id}"
                )

    def wait_for_save(self) -> None:
        """Wait for each document store before the next request can query it.

        Raises:
            RuntimeError: The server did not accept the submitted KV.
        """
        super().wait_for_save()
        for op in self._get_connector_metadata().requests:
            if op.direction == "STORE":
                future = self.worker_adapter.store_futures.get(op.request_id)
                if future is None or not future.result(timeout=self._timeout):
                    raise RuntimeError(f"MatKV store failed for {op.request_id}")

    def unregister_kv_caches(self) -> None:
        """Drop the borrowed rotary table before releasing the cache tensors."""
        self._release_rope()
        super().unregister_kv_caches()

    def restore_kv_caches(self) -> None:
        """Register the rotary table after vLLM wakes up."""
        super().restore_kv_caches()
        self._register_rope()

    def shutdown(self) -> None:
        """Release the server's reference to the worker's CUDA allocation."""
        try:
            self._release_rope()
        finally:
            super().shutdown()

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release pending lookups and report total skipped prompt tokens on success."""
        rid = request.request_id
        self._pending.pop(rid, None)
        reuse = self._reuse.pop(rid, None)
        delay, params = super().request_finished(request, block_ids)
        if reuse and params and "cached_token_stats" in params:
            stats = params["cached_token_stats"]
            count = min(reuse.plan.matched_tokens, request.num_computed_tokens)
            gpu = stats["num_vllm_cached_tokens"]
            extra = max(0, count - gpu)
            stats["num_lmcache_cached_tokens"] = (
                min(gpu, reuse.result.prefix_coverage_tokens) + extra
            )
            stats["num_lmcache_extra_cached_tokens"] = extra
        return delay, params

    def _register_rope(self) -> None:
        wrap = resolve_kv_wrapper_factory(self._device.type)
        worker = self.worker_adapter
        worker.req_client.cb_register_rope(
            worker.instance_id,
            [wrap(self._rope)],
            self._vllm_config.model_config.get_head_size(),
            True,
            [],
            [],
            [],
            "",
        ).result(timeout=self._timeout)
        self._registered_rope = True

    def _release_rope(self) -> None:
        if self._registered_rope:
            worker = self.worker_adapter
            worker.req_client.cb_unregister_rope(worker.instance_id).result(
                timeout=self._timeout
            )
            self._registered_rope = False
