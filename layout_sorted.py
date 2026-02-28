"""Sorted layout implementation.

This module contains only sorted-layout index build/query logic.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from cost_models import kwic_touch_work

LAYOUT_NAME = "sorted"


@dataclass
class SortedIndex:
    """Sorted layout stores (token, pos) pairs sorted by token then position."""

    pairs: list[tuple[str, int]]
    sorted_tokens: list[str]


def build_index(records: list[str], token_count: dict[str, int]) -> SortedIndex:
    """Build sorted index from token stream records."""

    pairs = sorted((token, pos) for pos, token in enumerate(records))
    sorted_tokens = [token for token, _ in pairs]
    return SortedIndex(pairs=pairs, sorted_tokens=sorted_tokens)


def run_point(index_object: SortedIndex, query: str) -> int:
    """Count exact token matches via binary-search range scan."""
    left = bisect.bisect_left(index_object.sorted_tokens, query)
    right = bisect.bisect_right(index_object.sorted_tokens, query)
    count = 0
    for _ in range(left, right):
        count += 1
    return count


def run_prefix(index_object: SortedIndex, query: str) -> int:
    """Count prefix matches using lower-bound + forward scan."""

    start = bisect.bisect_left(index_object.sorted_tokens, query)
    count = 0
    i = start
    while i < len(index_object.sorted_tokens) and index_object.sorted_tokens[i].startswith(query):
        count += 1
        i += 1
    return count


def run_kwic(index_object: SortedIndex, query: str) -> int:
    """KWIC-style count for sorted layout."""

    k = run_point(index_object, query)
    _ = kwic_touch_work(k)
    return k
