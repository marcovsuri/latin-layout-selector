"""Layout overhead calibration helpers."""

from __future__ import annotations

import random
import time
from typing import Any, Callable

from benchmarks import _median


def _measure_real_query_overhead_ns(func: Callable[[str], int], terms: list[str], repeats: int = 5) -> float:

    runs: list[float] = []
    warm = 0
    for term in terms[: min(50, len(terms))]:
        warm += int(func(term))

    for _ in range(max(1, int(repeats))):
        acc = 0
        t0 = time.perf_counter_ns()
        for term in terms:
            acc += int(func(term))
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0) / len(terms))
        if acc + warm == -1:
            print("unreachable")
    return _median(runs)


def calibrate_layout_overheads(
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    seed: int,
    hash_index: Any,
    hash_point_fn: Callable[[Any, str], int],
    hash_sorted_keys_index: Any,
    hash_sorted_keys_point_fn: Callable[[Any, str], int],
    trie_index: Any,
    trie_point_fn: Callable[[Any, str], int],
    trie_prefix_fn: Callable[[Any, str], int],
) -> dict[str, dict[str, float]]:
    """Calibrate real-query overheads per layout and query type."""

    keys = list(token_counts.keys())

    rng = random.Random(seed + 911)
    sample_size = min(2000, max(400, len(keys) * 3))
    weights = [float(token_counts[token]) for token in keys]
    sampled_terms = rng.choices(keys, weights=weights, k=sample_size)

    prefix_terms = list(prefix_counts.keys())
    if prefix_terms:
        prefix_weights = [float(prefix_counts[prefix])
                          for prefix in prefix_terms]
        sampled_prefixes = rng.choices(
            prefix_terms, weights=prefix_weights, k=sample_size)
    else:
        sampled_prefixes = ["a"] * sample_size

    hash_point = _measure_real_query_overhead_ns(
        lambda term: hash_point_fn(hash_index, term), sampled_terms)
    hash_sorted_keys_point = _measure_real_query_overhead_ns(
        lambda term: hash_sorted_keys_point_fn(
            hash_sorted_keys_index, term),
        sampled_terms,
    )
    trie_point = _measure_real_query_overhead_ns(
        lambda term: trie_point_fn(trie_index, term), sampled_terms)
    trie_prefix = _measure_real_query_overhead_ns(
        lambda prefix: trie_prefix_fn(trie_index, prefix), sampled_prefixes)

    return {
        "hash": {"point": hash_point, "kwic": hash_point},
        "hash_sorted_keys": {"point": hash_sorted_keys_point, "kwic": hash_sorted_keys_point},
        "trie": {"point": trie_point, "prefix": trie_prefix, "kwic": trie_point},
    }
