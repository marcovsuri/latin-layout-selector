"""Hash + sorted keys layout implementation.

This module contains only hash_sorted_keys index build/query logic.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from cost_models import kwic_touch_work

LAYOUT_NAME = "hash_sorted_keys"


@dataclass
class HashSortedKeysIndex:
    """Hash index with sorted unique keys for faster prefix ranges."""

    counts: dict[str, int]
    sorted_keys: list[str]


def build_index(records: list[str], token_count: dict[str, int]) -> HashSortedKeysIndex:
    """Build hash+sorted-keys index."""
    return HashSortedKeysIndex(counts=token_count, sorted_keys=sorted(token_count.keys()))


def run_point(index_object: HashSortedKeysIndex, query: str) -> int:
    """Point count via dictionary lookup."""
    return index_object.counts.get(query, 0)


def run_prefix(index_object: HashSortedKeysIndex, query: str) -> int:
    """Prefix count via binary search on sorted keys + matched-key scan."""

    start = bisect.bisect_left(index_object.sorted_keys, query)
    total = 0
    i = start
    while i < len(index_object.sorted_keys) and index_object.sorted_keys[i].startswith(query):
        total += index_object.counts[index_object.sorted_keys[i]]
        i += 1
    return total


def run_kwic(index_object: HashSortedKeysIndex, query: str) -> int:
    """KWIC-style count for hash+sorted-keys layout."""

    k = run_point(index_object, query)
    _ = kwic_touch_work(k)
    return k
