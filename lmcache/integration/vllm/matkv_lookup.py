# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass

# First Party
from lmcache.v1.common.custom_types import CBMatchResult, CBUnifiedLookupResult


@dataclass(frozen=True)
class MatKVLookupPlan:
    """Token positions use half-open intervals in the current prompt."""

    prefix_tokens: int
    segments: tuple[CBMatchResult, ...]
    gaps: tuple[tuple[int, int], ...]
    matched_tokens: int

    def prefix_store_limit(self, limit: int | None = None) -> int | None:
        """Bound prefix storage by the first PIC span selected for this prompt.

        Args:
            limit: Existing token limit, or None for unrestricted storage.
        Returns:
            The exclusive token boundary, or None if neither limit applies.
        """
        if not self.segments:
            return limit
        start = self.segments[0].cur_st
        return start if limit is None else min(start, limit)


def build_matkv_lookup_plan(
    result: CBUnifiedLookupResult,
    prompt_tokens: int,
    chunk_size: int,
    gpu_tokens: int = 0,
) -> MatKVLookupPlan:
    """Preserve the server's matched ranges and compute uncached input spans.

    Args:
        result: Complete unified lookup for the current request.
        prompt_tokens: Number of input tokens including the question.
        chunk_size: Server storage unit in tokens.
        gpu_tokens: Exact local prefix already in vLLM's shared blocks.

    Returns:
        Prefix, additional transfers, forward spans and total tokens skipped.
        The final token always supplies next-token logits.
    Raises:
        ValueError: Unsupported segmented prefixes, invalid lengths or ranges.
    """
    if result.segmented_prefix_segments:
        raise ValueError("MatKV does not support segmented prefixes in lookup results")
    prefix = result.prefix_coverage_tokens
    if prompt_tokens < 1 or chunk_size < 1 or not 0 <= prefix <= prompt_tokens:
        raise ValueError("Invalid prompt length, chunk size or prefix coverage")
    if not 0 <= gpu_tokens <= prompt_tokens:
        raise ValueError("Invalid GPU prefix coverage")
    candidates = sorted(result.non_prefix_segments, key=lambda m: m.cur_st)
    gaps: list[tuple[int, int]] = []
    segments = []
    previous_end = prefix
    prefix = max(prefix, gpu_tokens)
    cursor = prefix
    for match in candidates:
        if (
            match.cur_st < previous_end
            or match.cur_ed > prompt_tokens
            or match.old_st < 0
            or match.old_ed - match.old_st != chunk_size
            or match.cur_ed - match.cur_st != chunk_size
        ):
            raise ValueError(
                f"Invalid or overlapping CacheBlend range at {match.cur_st}"
            )
        previous_end = match.cur_ed
        # Scatter writes a whole chunk. Never overwrite a shared GPU block.
        if match.cur_st < gpu_tokens:
            continue
        segments.append(match)
        if cursor < match.cur_st:
            gaps.append((cursor, match.cur_st))
        cursor = match.cur_ed
    # vLLM needs one forward position for the first sampled token.
    gaps.append((min(cursor, prompt_tokens - 1), prompt_tokens))
    skipped = prompt_tokens - sum(end - start for start, end in gaps)
    return MatKVLookupPlan(prefix, tuple(segments), tuple(gaps), skipped)
