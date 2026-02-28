"""Workload generation helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Query:
    qtype: str
    term: str


def _prepare_sampling_pools(token_counts: dict[str, int], prefix_counts: dict[str, int]) -> tuple[list[str], list[float], list[str], list[float]]:
    token_terms = list(token_counts.keys())
    token_weights = [float(token_counts[t]) for t in token_terms]
    prefix_terms = list(prefix_counts.keys())
    prefix_weights = [float(prefix_counts[p]) for p in prefix_terms]

    return token_terms, token_weights, prefix_terms, prefix_weights


def generate_workload(
    query_count: int,
    mix: tuple[float, float, float],
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    seed: int,
) -> list[Query]:
    query_count = max(int(query_count), 1)
    point_w, prefix_w, kwic_w = mix
    token_terms, token_weights, prefix_terms, prefix_weights = _prepare_sampling_pools(
        token_counts, prefix_counts)
    rng = random.Random(seed)

    workload: list[Query] = []
    qtypes = ["point", "prefix", "kwic_count"]
    qweights = [point_w, prefix_w, kwic_w]
    for _ in range(query_count):
        qtype = rng.choices(qtypes, weights=qweights, k=1)[0]
        if qtype == "prefix":
            term = rng.choices(prefix_terms, weights=prefix_weights, k=1)[0]
        else:
            term = rng.choices(token_terms, weights=token_weights, k=1)[0]
        workload.append(Query(qtype=qtype, term=term))
    return workload
