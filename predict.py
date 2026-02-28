from __future__ import annotations

from typing import Any

import numpy as np

from model_types import PrimitiveModels


def predict_sorted_total_ns(
    workload: list[Any],
    models: PrimitiveModels,
    num_tokal_tokens: int,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
) -> float:
    total = 0.0
    for query in workload:
        if query.qtype == "point":
            k = token_counts.get(query.term, 0)
            total += models.binsearch_cost(num_tokal_tokens) + \
                models.tuple_scan_cost(k)
        elif query.qtype == "prefix":
            k = prefix_counts.get(query.term, 0)
            total += models.binsearch_cost(num_tokal_tokens) + \
                models.tuple_scan_cost(k)
        else:
            k = token_counts.get(query.term, 0)
            total += models.binsearch_cost(num_tokal_tokens) + \
                models.tuple_scan_cost(
                    k) + models.kwic_touch_cost(k)
    return total


def predict_hash_total_ns(
    workload: list[Any],
    models: PrimitiveModels,
    vocab_v: int,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
) -> float:
    total = 0.0
    for query in workload:
        if query.qtype == "point":
            total += models.overhead("hash", "point")
        elif query.qtype == "prefix":
            k = prefix_counts.get(query.term, 0)
            total += models.keyscan_cost(vocab_v) + models.scan_cost(k)
        else:
            k = token_counts.get(query.term, 0)
            total += models.overhead("hash", "kwic") + \
                models.kwic_touch_cost(k)
    return total


def predict_hash_sorted_keys_total_ns(
    workload: list[Any],
    models: PrimitiveModels,
    vocab_v: int,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    prefix_unique_key_counts: dict[str, int],
) -> float:
    total = 0.0
    for query in workload:
        if query.qtype == "point":
            total += models.overhead("hash_sorted_keys", "point")
        elif query.qtype == "prefix":
            key_matches = prefix_unique_key_counts.get(query.term, 0)
            total += (
                models.binsearch_cost(vocab_v)
                + models.keyrange_scan_cost(key_matches)
                + models.dict_get_cost(key_matches)
                + 0.25 * models.scan_cost(key_matches)
                + models.overhead("hash_sorted_keys", "point")
            )
        else:
            k = token_counts.get(query.term, 0)
            total += models.overhead("hash_sorted_keys",
                                     "kwic") + models.kwic_touch_cost(k)
    return total


def predict_trie_total_ns(
    workload: list[Any],
    models: PrimitiveModels,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
) -> float:
    total = 0.0
    for query in workload:
        term_len = len(query.term)
        if query.qtype == "point":
            total += models.overhead("trie", "point") + \
                models.trie_walk_cost(term_len)
        elif query.qtype == "prefix":
            total += models.overhead("trie", "prefix") + \
                models.trie_walk_cost(term_len)
        else:
            k_occ = token_counts.get(query.term, 0)
            total += models.overhead("trie", "kwic") + models.trie_walk_cost(
                term_len) + models.kwic_touch_cost(k_occ)
    return total


PREDICT_TOTAL = {
    "sorted": predict_sorted_total_ns,
    "hash": predict_hash_total_ns,
    "hash_sorted_keys": predict_hash_sorted_keys_total_ns,
    "trie": predict_trie_total_ns,
}


def predicted_point_costs_ns_per_query(
    workload: list[Any],
    models: PrimitiveModels,
    num_total_tokens: int,
    token_counts: dict[str, int],
) -> dict[str, float]:
    point_terms = [query.term for query in workload if query.qtype == "point"]
    if point_terms:
        sorted_costs = [models.binsearch_cost(
            num_total_tokens) + models.tuple_scan_cost(token_counts.get(term, 0)) for term in point_terms]
        trie_costs = [models.overhead(
            "trie", "point") + models.trie_walk_cost(len(term)) for term in point_terms]
        sorted_avg = float(np.mean(np.array(sorted_costs, dtype=float)))
        trie_avg = float(np.mean(np.array(trie_costs, dtype=float)))
    else:
        sorted_avg = float(models.binsearch_cost(num_total_tokens))
        trie_avg = float(models.overhead("trie", "point") +
                         models.trie_walk_cost(3))

    return {
        "sorted": sorted_avg,
        "hash": float(models.overhead("hash", "point")),
        "hash_sorted_keys": float(models.overhead("hash_sorted_keys", "point")),
        "trie": trie_avg,
    }
