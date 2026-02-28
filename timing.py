from __future__ import annotations

import statistics
import time

from workloads import Query


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def _run_workload_once(layout, layout_index, workload: list[Query]) -> int:
    acc = 0
    for query in workload:
        if query.qtype == "point":
            acc += layout.point_fn(layout_index, query.term)
        elif query.qtype == "prefix":
            acc += layout.prefix_fn(layout_index, query.term)
        else:
            k = layout.kwic_fn(layout_index, query.term)
            acc += k + (k & 7)
    return acc


def _time_block_ns(run_once, repeats: int) -> float:
    repeats = max(int(repeats), 1)
    warm = int(run_once())
    times: list[float] = []
    acc_guard = 0
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        acc_guard += int(run_once())
        t1 = time.perf_counter_ns()
        times.append(float(t1 - t0))
    if warm + acc_guard == -1:
        print("unreachable")
    return _median(times)


def time_layout_total_ns(layout, layout_index, workload: list[Query], repeats: int) -> float:
    return _time_block_ns(lambda: _run_workload_once(layout, layout_index, workload), repeats)
