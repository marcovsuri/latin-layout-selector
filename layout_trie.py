"""Trie layout implementation.

This module contains only trie index build/query logic.
"""

from __future__ import annotations

from dataclasses import dataclass

from cost_models import kwic_touch_work

LAYOUT_NAME = "trie"


@dataclass
class TrieNode:
    """One trie node.

    - children: next character -> child node
    - subtree_occ: total occurrences of all words under this node
    - terminal_occ: occurrences of the exact token ending at this node
    """

    children: dict[str, "TrieNode"]
    subtree_occ: int
    terminal_occ: int


@dataclass
class TrieIndex:
    """Simple trie layout wrapper."""

    root: TrieNode


def _new_trie_node() -> TrieNode:
    return TrieNode(children={}, subtree_occ=0, terminal_occ=0)


def build_index(records: list[str], token_count: dict[str, int]) -> TrieIndex:
    """Build trie from token->occurrence counts."""

    root = _new_trie_node()
    for token, occ in token_count.items():
        if occ <= 0:
            continue
        node = root
        node.subtree_occ += occ
        for ch in token:
            if ch not in node.children:
                node.children[ch] = _new_trie_node()
            node = node.children[ch]
            node.subtree_occ += occ
        node.terminal_occ += occ
    return TrieIndex(root=root)


def run_point(index_object: TrieIndex, query: str) -> int:
    """Exact match count in trie."""
    node = index_object.root
    for ch in query:
        if ch not in node.children:
            return 0
        node = node.children[ch]
    return node.terminal_occ


def run_prefix(index_object: TrieIndex, query: str) -> int:
    """Prefix count in trie via subtree occurrence sum."""

    node = index_object.root
    for ch in query:
        if ch not in node.children:
            return 0
        node = node.children[ch]
    return node.subtree_occ


def run_kwic(index_object: TrieIndex, query: str) -> int:
    """KWIC-style count for trie layout."""

    k = run_point(index_object, query)
    _ = kwic_touch_work(k)
    return k
