from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CalibrationData:
    scan_ns: dict[int, float]
    scan_tuple_ns: dict[int, float]
    binsearch_ns: dict[int, float]
    dict_get_ns: dict[int, float]
    keyscan_prefix_ns: dict[int, float]
    kwic_touch_ns: dict[int, float]
    trie_walk_ns: dict[int, float]


@dataclass
class LinearModel:
    slope: float
    intercept: float

    def cost(self, x: int) -> float:
        x = max(int(x), 0)
        return max(self.slope * x + self.intercept, 0.0)


@dataclass
class Log2Model:
    coef: float
    intercept: float

    def cost(self, n: int) -> float:
        n = max(int(n), 2)
        return max(self.coef * math.log2(n) + self.intercept, 0.0)


@dataclass
class PrimitiveModels:
    scan: LinearModel
    tuple_scan: LinearModel
    keyscan: LinearModel
    kwic_touch: LinearModel
    trie_walk: LinearModel
    binsearch: Log2Model
    dict_get_per_get: float
    overhead_ns: dict[str, dict[str, float]]

    def scan_cost(self, n: int) -> float:
        return self.scan.cost(n)

    def tuple_scan_cost(self, k: int) -> float:
        return self.tuple_scan.cost(k)

    def binsearch_cost(self, n: int) -> float:
        return self.binsearch.cost(n)

    def keyscan_cost(self, v: int) -> float:
        return self.keyscan.cost(v)

    def dict_get_cost(self, k: int) -> float:
        return max(float(self.dict_get_per_get) * max(int(k), 0), 0.0)

    def kwic_touch_cost(self, m: int) -> float:
        return self.kwic_touch.cost(m)

    def keyrange_scan_cost(self, k_keys: int) -> float:
        return self.tuple_scan_cost(k_keys)

    def trie_walk_cost(self, length_l: int) -> float:
        return self.trie_walk.cost(length_l)

    def overhead(self, layout_name: str, qtype: str) -> float:
        layout = self.overhead_ns.get(layout_name, {})
        if qtype in layout:
            return float(layout[qtype])
        if "point" in layout:
            return float(layout["point"])
        return 0.0


def kwic_touch_work(match_count: int) -> int:
    # simulate per-match touch work
    touch = 0
    for i in range(max(0, int(match_count))):
        touch += ((i * 7) ^ 3) & 15
    return touch
