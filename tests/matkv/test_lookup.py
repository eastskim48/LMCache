# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest

# First Party
from lmcache.integration.vllm.matkv_lookup import build_matkv_lookup_plan
from lmcache.v1.common.custom_types import CBMatchResult, CBUnifiedLookupResult


def test_unaligned_documents() -> None:
    """Both complete documents survive a short header and a partial last block."""
    a = CBMatchResult(0, 256, 7, 263, b"a")
    b = CBMatchResult(0, 256, 263, 519, b"b")
    plan = build_matkv_lookup_plan(CBUnifiedLookupResult(0, [a, b]), 520, 256)
    assert plan.gaps == ((0, 7), (519, 520))
    assert plan.matched_tokens == 512
    assert plan.prefix_tokens == 0
    assert plan.segments == (a, b)


def test_multiple_gaps() -> None:
    """Preserve multiple gaps between shifted and repeated PIC hits."""
    a = CBMatchResult(0, 4, 5, 9, b"a")
    b = CBMatchResult(0, 4, 12, 16, b"b")
    c = CBMatchResult(0, 4, 17, 21, b"a")
    plan = build_matkv_lookup_plan(CBUnifiedLookupResult(4, [a, c, b]), 23, 4)
    assert plan.gaps == ((4, 5), (9, 12), (16, 17), (21, 23))
    assert plan.matched_tokens == 16
    assert plan.segments == (a, b, c)


@pytest.mark.parametrize("gpu", [0, 16])
def test_reject_segmented_prefix(gpu: int) -> None:
    """Reject segmented prefixes even when a GPU hit would mask them."""
    pic = CBMatchResult(0, 4, 17, 21, b"a")
    segment = CBMatchResult(12, 16, 12, 16, b"b")
    result = CBUnifiedLookupResult(4, [pic], [segment])
    with pytest.raises(ValueError, match="MatKV does not support segmented prefix"):
        build_matkv_lookup_plan(result, 23, 4, gpu)


@pytest.mark.parametrize("limit,expected", [(None, 5), (0, 0), (3, 3), (9, 5)])
def test_prefix_store_limit(limit: int | None, expected: int) -> None:
    """Respect tighter offload limits and the first of multiple PIC hits."""
    first = CBMatchResult(0, 4, 5, 9, b"a")
    last = CBMatchResult(0, 4, 12, 16, b"b")
    result = CBUnifiedLookupResult(0, [last, first])
    assert build_matkv_lookup_plan(result, 17, 4).prefix_store_limit(limit) == expected
    assert build_matkv_lookup_plan(result, 17, 4, 13).prefix_store_limit(limit) == limit


def test_full_prompt() -> None:
    """A prompt ending in a document still needs logits from its last token."""
    a = CBMatchResult(0, 4, 4, 8, b"a")
    plan = build_matkv_lookup_plan(CBUnifiedLookupResult(4, [a]), 8, 4)
    assert plan.gaps == ((7, 8),)
    assert plan.matched_tokens == 7


@pytest.mark.parametrize("start", [2, 6])
def test_invalid_match(start: int) -> None:
    """Reject prefix overlaps and matches extending beyond the prompt."""
    a = CBMatchResult(0, 4, start, start + 4, b"a")
    with pytest.raises(ValueError):
        build_matkv_lookup_plan(CBUnifiedLookupResult(4, [a]), 9, 4)


@pytest.mark.parametrize("gpu", [0, 2, 4, 5, 6, 9, 10, 13, 14])
def test_gpu_overlap(gpu: int) -> None:
    """Drop whole PIC chunks overlapping GPU hits and keep later ones."""
    a = CBMatchResult(0, 4, 5, 9, b"a")
    b = CBMatchResult(0, 4, 9, 13, b"b")
    result = CBUnifiedLookupResult(4, [a, b])
    plan = build_matkv_lookup_plan(result, 15, 4, gpu)
    assert plan.prefix_tokens == max(4, gpu)
    expected = (a, b) if gpu <= 5 else (b,) if gpu <= 9 else ()
    assert plan.segments == expected
    assert plan.prefix_store_limit() == (expected[0].cur_st if expected else None)
    cached = set(range(max(4, gpu)))
    for match in expected:
        cached.update(range(match.cur_st, match.cur_ed))
    assert plan.matched_tokens == len(cached)
    assert [i for start, end in plan.gaps for i in range(start, end)] == sorted(
        set(range(15)) - cached
    )


def test_gpu_full_prompt() -> None:
    """Reserve the last position even when both levels match the prompt."""
    plan = build_matkv_lookup_plan(CBUnifiedLookupResult(8, []), 8, 4, 4)
    assert plan.matched_tokens == 7
    assert plan.gaps == ((7, 8),)
