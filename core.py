"""Core facade: layout registry + thin wrappers around helper modules."""

from __future__ import annotations
from dataclasses import dataclass

import benchmarks
import cost_models
import layout_hash
import layout_hash_sorted_keys
import layout_sorted
import layout_trie
from outputs import ensure_output_dirs as _ensure_output_dirs
from outputs import save_outputs as _save_outputs
import phase_experiment
from timing import time_layout_total_ns
from typing import Any, Callable


@dataclass
class LayoutSpec:
    build_index_fn: Callable
    point_fn: Callable
    kwic_fn: Callable
    prefix_fn: Callable


LAYOUTS = {
    "sorted": LayoutSpec(layout_sorted.build_index, layout_sorted.run_point, layout_sorted.run_kwic, layout_sorted.run_prefix),
    "hash": LayoutSpec(layout_hash.build_index, layout_hash.run_point, layout_hash.run_kwic, layout_hash.run_prefix),
    "hash_sorted_keys": LayoutSpec(layout_hash_sorted_keys.build_index, layout_hash_sorted_keys.run_point, layout_hash_sorted_keys.run_kwic, layout_hash_sorted_keys.run_prefix),
    "trie": LayoutSpec(layout_trie.build_index, layout_trie.run_point, layout_trie.run_kwic, layout_trie.run_prefix),
}

CODE_TO_NAME = {0: "sorted", 1: "hash", 2: "hash_sorted_keys", 3: "trie"}


def build_sorted_layout_index(token_stream: list[str]):
    return LAYOUTS["sorted"].build_index_fn(token_stream, None)


def build_hash_layout_index(token_counts: dict[str, int]):
    return LAYOUTS["hash"].build_index_fn([], token_counts)


def build_hash_with_sorted_keys_layout_index(token_counts: dict[str, int]):
    return LAYOUTS["hash_sorted_keys"].build_index_fn([], token_counts)


def build_trie_index(token_counts: dict[str, int]):
    return LAYOUTS["trie"].build_index_fn([], token_counts)


def calibrate_primitives(fast: bool, seed: int, token_counts: dict[str, int], trie_index: Any):
    return benchmarks.calibrate_primitives(
        fast=fast,
        seed=seed,
        token_counts=token_counts,
        trie_index=trie_index,
        trie_point_fn=LAYOUTS["trie"].point_fn,
    )


def fit_models(
    calibration,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    hash_index,
    hash_sorted_keys_index,
    trie_index,
    seed: int,
):
    overhead_inputs = {
        "hash_index": hash_index,
        "hash_point_fn": LAYOUTS["hash"].point_fn,
        "hash_sorted_keys_index": hash_sorted_keys_index,
        "hash_sorted_keys_point_fn": LAYOUTS["hash_sorted_keys"].point_fn,
        "trie_index": trie_index,
        "trie_point_fn": LAYOUTS["trie"].point_fn,
        "trie_prefix_fn": LAYOUTS["trie"].prefix_fn,
    }
    return cost_models.fit_models(
        calibration=calibration,
        token_counts=token_counts,
        prefix_counts=prefix_counts,
        seed=seed,
        overhead_inputs=overhead_inputs,
    )


def run_phase_experiment(
    sorted_index,
    hash_index,
    hash_sorted_keys_index,
    trie_index,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    prefix_unique_key_counts: dict[str, int],
    models,
    num_total_tokens: int,
    num_vocab: int,
    query_count: int,
    grid_step: float,
    seed: int,
    fast: bool,
    p_max: float = 1.0,
    r_max: float = 1.0,
    num_seeds: int = 1,
):
    return phase_experiment.run(
        sorted_index=sorted_index,
        hash_index=hash_index,
        hash_sorted_keys_index=hash_sorted_keys_index,
        trie_index=trie_index,
        token_counts=token_counts,
        prefix_counts=prefix_counts,
        prefix_unique_key_counts=prefix_unique_key_counts,
        models=models,
        num_total_tokens=num_total_tokens,
        num_vocab=num_vocab,
        query_count=query_count,
        grid_step=grid_step,
        seed=seed,
        fast=fast,
        p_max=p_max,
        r_max=r_max,
        num_seeds=num_seeds,
        code_to_name=CODE_TO_NAME,
        layouts=LAYOUTS,
    )
