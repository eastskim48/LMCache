# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.27.1 scheduling for MatKV."""

# Standard
from typing import Any, cast

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

# First Party
from lmcache.integration.vllm.matkv_connector import MatKVConnector


class _MatKVCacheManager:
    """Keep PIC blocks out of vLLM's prefix index without changing allocation."""

    def __init__(self, manager: KVCacheManager, connector: MatKVConnector) -> None:
        self.manager = manager
        self.connector = connector

    def __getattr__(self, name: str) -> Any:
        return getattr(self.manager, name)

    def allocate_slots(
        self, request: Request, num_new_tokens: int, **kwargs: Any
    ) -> KVCacheBlocks | None:
        """Publish only the completed prefix when prefill reaches the first PIC."""
        limit = self.connector.first_pic_start(request.request_id)
        if limit is not None:
            # Allocation can cover the whole prompt before the first forward.
            kwargs["delay_cache_blocks"] = True
            if limit > 0 and request.num_computed_tokens == limit:
                self.manager.cache_blocks(request, limit)
        return self.manager.allocate_slots(request, num_new_tokens, **kwargs)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Bound explicit publication after asynchronous prefix loads."""
        limit = self.connector.first_pic_start(request.request_id)
        if limit is not None:
            num_computed_tokens = min(num_computed_tokens, limit)
        self.manager.cache_blocks(request, num_computed_tokens)


class MatKVScheduler(Scheduler):
    """Schedule only uncached spans after vLLM has reserved the prompt blocks."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.kv_cache_manager.enable_caching and isinstance(
            self.connector, MatKVConnector
        ):
            self.kv_cache_manager = cast(
                KVCacheManager,
                _MatKVCacheManager(self.kv_cache_manager, self.connector),
            )

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Restrict each forward before vLLM updates computed and in-flight counts."""
        if not isinstance(connector, MatKVConnector):
            raise TypeError("MatKVScheduler requires MatKVConnector")
        output = scheduler_output
        cached = output.scheduled_cached_reqs
        indices = {rid: i for i, rid in enumerate(cached.req_ids)}
        new = {item.req_id: item for item in output.scheduled_new_reqs}
        jumps = []
        for rid, budget in output.num_scheduled_tokens.items():
            request = self.requests[rid]
            start, count = connector.next_span(rid, request.num_computed_tokens, budget)
            if start == request.num_computed_tokens and count == budget:
                continue
            if (
                self.use_v2_model_runner
                and rid in indices
                and start != request.num_computed_tokens
            ):
                jumps.append(indices[rid])
            request.num_computed_tokens = start
            if rid in new:
                new[rid].num_computed_tokens = start
            else:
                cached.num_computed_tokens[indices[rid]] = start
            output.num_scheduled_tokens[rid] = count
            output.total_num_scheduled_tokens -= budget - count
        metadata = connector.build_connector_meta(output)
        # vLLM 0.27.1 runner V2 advances a separate GPU cursor. Only a full
        # request update stages a new cursor on device. Keep the allocated pages.
        for index in sorted(jumps, reverse=True):
            rid = cached.req_ids.pop(index)
            cached.new_block_ids.pop(index)
            cached.num_computed_tokens.pop(index)
            cached.num_output_tokens.pop(index)
            if cached.new_token_ids:
                cached.new_token_ids.pop(index)
            cached.all_token_ids.pop(rid, None)
            cached.resumed_req_ids.discard(rid)
            request = self.requests[rid]
            output.scheduled_new_reqs.append(
                NewRequestData.from_request(
                    request,
                    self.kv_cache_manager.get_block_ids(rid),
                    list(request.all_token_ids),
                )
            )
        return metadata
