"""Primitive benchmark helpers and calibration."""

from __future__ import annotations

import bisect
import random
import statistics
import time
from typing import Any, Callable

import numpy as np

from model_types import CalibrationData, kwic_touch_work


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def _fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def _xy_from_samples(samples: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(sorted(samples.keys()), dtype=float)
    y = np.array([samples[int(v)] for v in x], dtype=float)
    return x, y


def _benchmark_scan_ns(n: int, repeats: int, warmups: int) -> float:
    arr = np.arange(n, dtype=np.int64)
    for _ in range(warmups):
        _ = int(arr.sum())

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = int(arr.sum())
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0))
    return _median(runs)


def _benchmark_scan_tuple_ns(k: int, repeats: int, warmups: int) -> float:
    pairs = [(i, i + 1) for i in range(k)]

    def one_run() -> int:
        acc = 0
        for a, b in pairs:
            acc += (a + b) & 7
        return acc

    for _ in range(warmups):
        _ = one_run()

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = one_run()
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0))
    return _median(runs)


def _benchmark_binsearch_ns(n: int, repeats: int, warmups: int, lookups_per_run: int, seed: int) -> float:
    rng = random.Random(seed + n)
    arr = list(range(0, n * 2, 2))
    keys = [rng.randrange(0, n * 2) for _ in range(lookups_per_run)]

    def one_run() -> int:
        acc = 0
        for key in keys:
            acc += bisect.bisect_left(arr, key)
        return acc

    for _ in range(warmups):
        _ = one_run()

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = one_run()
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0) / lookups_per_run)
    return _median(runs)


def _benchmark_dict_get_ns(k: int, repeats: int, warmups: int, seed: int, vocab_size: int) -> float:
    k = max(int(k), 1)
    vocab_size = max(int(vocab_size), 1)
    rng = random.Random(seed + k * 19)
    table = {f"token_{i:06d}": i for i in range(vocab_size)}
    key_pool = list(table.keys())
    keys = [rng.choice(key_pool) for _ in range(k)]

    def one_run() -> int:
        acc = 0
        for key in keys:
            acc += table.get(key, 0)
        return acc

    for _ in range(warmups):
        _ = one_run()

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = one_run()
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0))
    return _median(runs)


def _benchmark_keyscan_prefix_ns(v: int, repeats: int, warmups: int, seed: int) -> float:
    rng = random.Random(seed + v * 13)
    keys = [f"tok{i:07d}" for i in range(v)]
    prefixes = [rng.choice(keys)[:2] for _ in range(
        max(10, min(200, v)))] if keys else ["to"]

    def one_run(prefix: str) -> int:
        count = 0
        for key in keys:
            if key.startswith(prefix):
                count += 1
        return count

    for _ in range(warmups):
        _ = one_run(rng.choice(prefixes))

    runs: list[float] = []
    for _ in range(repeats):
        pref = rng.choice(prefixes)
        t0 = time.perf_counter_ns()
        _ = one_run(pref)
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0))
    return _median(runs)


def _benchmark_kwic_touch_ns(m: int, repeats: int, warmups: int) -> float:
    for _ in range(warmups):
        _ = kwic_touch_work(m)

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = kwic_touch_work(m)
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0))
    return _median(runs)


def _benchmark_trie_walk_ns(
    trie_index: Any,
    trie_point_fn: Callable[[Any, str], int],
    token_counts: dict[str, int],
    length_l: int,
    repeats: int,
    warmups: int,
    seed: int,
) -> float:
    length_l = max(1, int(length_l))
    keys = list(token_counts.keys())
    rng = random.Random(seed + length_l * 17)

    if keys:
        queries: list[str] = []
        sample_count = min(1500, max(300, len(keys) * 3))
        for _ in range(sample_count):
            term = rng.choice(keys)
            prefix = term[:length_l] if len(term) >= length_l else term
            queries.append(prefix)
    else:
        queries = ["a" * length_l for _ in range(400)]

    def one_run() -> int:
        acc = 0
        for query in queries:
            acc += 1 if trie_point_fn(trie_index, query) >= 0 else 0
        return acc

    for _ in range(warmups):
        _ = one_run()

    runs: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        _ = one_run()
        t1 = time.perf_counter_ns()
        runs.append(float(t1 - t0) / len(queries))
    return _median(runs)


def calibrate_primitives(
    fast: bool,
    seed: int,
    token_counts: dict[str, int],
    trie_index: Any,
    trie_point_fn: Callable[[Any, str], int],
) -> CalibrationData:
    """Run primitive benchmarks and return calibration samples."""

    if fast:
        n_values = [256, 512, 1024, 2048, 4096, 8192, 16384]
        repeats = 6
        warmups = 2
        lookups = 300
        kwic_m_values = [1, 2, 4, 8, 16, 32, 64]
    else:
        n_values = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
        repeats = 10
        warmups = 3
        lookups = 800
        kwic_m_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    scan_ns: dict[int, float] = {}
    scan_tuple_ns: dict[int, float] = {}
    binsearch_ns: dict[int, float] = {}
    dict_get_ns: dict[int, float] = {}
    keyscan_prefix_ns: dict[int, float] = {}
    kwic_touch_ns: dict[int, float] = {}
    trie_walk_ns: dict[int, float] = {}

    dict_vocab_size = max(len(token_counts), 20_000)
    for n in n_values:
        scan_ns[n] = _benchmark_scan_ns(n=n, repeats=repeats, warmups=warmups)
        scan_tuple_ns[n] = _benchmark_scan_tuple_ns(
            k=n, repeats=repeats, warmups=warmups)
        binsearch_ns[n] = _benchmark_binsearch_ns(
            n=n,
            repeats=repeats,
            warmups=warmups,
            lookups_per_run=lookups,
            seed=seed,
        )
        dict_get_ns[n] = _benchmark_dict_get_ns(
            k=n,
            repeats=repeats,
            warmups=warmups,
            seed=seed,
            vocab_size=dict_vocab_size,
        )
        keyscan_prefix_ns[n] = _benchmark_keyscan_prefix_ns(
            v=n, repeats=repeats, warmups=warmups, seed=seed)

    for m in kwic_m_values:
        kwic_touch_ns[m] = _benchmark_kwic_touch_ns(
            m=m, repeats=repeats, warmups=warmups)

    l_values = [1, 2, 3, 4, 5, 6, 8, 10] if fast else [
        1, 2, 3, 4, 5, 6, 8, 10, 12]
    for length_l in l_values:
        trie_walk_ns[length_l] = _benchmark_trie_walk_ns(
            trie_index=trie_index,
            token_counts=token_counts,
            length_l=length_l,
            repeats=repeats,
            warmups=warmups,
            seed=seed,
            trie_point_fn=trie_point_fn,
        )

    return CalibrationData(
        scan_ns=scan_ns,
        scan_tuple_ns=scan_tuple_ns,
        binsearch_ns=binsearch_ns,
        dict_get_ns=dict_get_ns,
        keyscan_prefix_ns=keyscan_prefix_ns,
        kwic_touch_ns=kwic_touch_ns,
        trie_walk_ns=trie_walk_ns,
    )
