"""Hash layout implementation.

This module contains only hash-layout index build/query logic.
"""

from __future__ import annotations

from dataclasses import dataclass

from cost_models import kwic_touch_work

LAYOUT_NAME = "hash"


@dataclass
class HashIndex:
    """Hash layout stores token counts."""

    counts: dict[str, int]


def build_index(records: list[str], token_count: dict[str, int]) -> HashIndex:
    """Build hash index from token counts if available."""
    return HashIndex(counts=token_count)


def run_point(index_object: HashIndex, query: str) -> int:
    """Point count via dictionary lookup."""
    return index_object.counts.get(query, 0)


def run_prefix(index_object: HashIndex, query: str) -> int:
    """Prefix count by scanning all keys."""

    total = 0
    for token, count in index_object.counts.items():
        if token.startswith(query):
            total += count
    return total


def run_kwic(index_object: HashIndex, query: str) -> int:
    """KWIC-style count for hash layout."""

    k = run_point(index_object, query)
    _ = kwic_touch_work(k)
    return k
