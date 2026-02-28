"""Public facade for cost model calibration and prediction."""

from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks import _fit_linear, _median, _xy_from_samples
from model_types import CalibrationData, LinearModel, Log2Model, PrimitiveModels, kwic_touch_work
from overheads import calibrate_layout_overheads
from predict import (
    PREDICT_TOTAL,
    predict_hash_sorted_keys_total_ns,
    predict_hash_total_ns,
    predict_sorted_total_ns,
    predict_trie_total_ns,
    predicted_point_costs_ns_per_query,
)


def fit_models(
    calibration: CalibrationData,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    seed: int,
    overhead_inputs: dict[str, Any],
) -> PrimitiveModels:
    """Fit primitive models and attach calibrated overheads."""

    x_scan, y_scan = _xy_from_samples(calibration.scan_ns)
    x_tuple, y_tuple = _xy_from_samples(calibration.scan_tuple_ns)
    x_bin, y_bin = _xy_from_samples(calibration.binsearch_ns)
    x_dict_get, y_dict_get = _xy_from_samples(calibration.dict_get_ns)
    x_key, y_key = _xy_from_samples(calibration.keyscan_prefix_ns)
    x_kwic, y_kwic = _xy_from_samples(calibration.kwic_touch_ns)
    x_trie, y_trie = _xy_from_samples(calibration.trie_walk_ns)

    scan_slope, scan_intercept = _fit_linear(x_scan, y_scan)
    tuple_scan_slope, tuple_scan_intercept = _fit_linear(x_tuple, y_tuple)
    binsearch_coef, binsearch_intercept = _fit_linear(np.log2(x_bin), y_bin)
    dict_get_per_get_samples = [float(y) / float(x)
                                for x, y in zip(x_dict_get, y_dict_get) if x > 0]
    dict_get_per_get = _median(
        dict_get_per_get_samples) if dict_get_per_get_samples else 0.0
    keyscan_slope, keyscan_intercept = _fit_linear(x_key, y_key)
    kwic_touch_slope, kwic_touch_intercept = _fit_linear(x_kwic, y_kwic)
    trie_walk_slope, trie_walk_intercept = _fit_linear(x_trie, y_trie)

    overheads = calibrate_layout_overheads(
        token_counts=token_counts,
        prefix_counts=prefix_counts,
        seed=seed,
        **overhead_inputs,
    )

    return PrimitiveModels(
        scan=LinearModel(scan_slope, scan_intercept),
        tuple_scan=LinearModel(tuple_scan_slope, tuple_scan_intercept),
        keyscan=LinearModel(keyscan_slope, keyscan_intercept),
        kwic_touch=LinearModel(kwic_touch_slope, kwic_touch_intercept),
        trie_walk=LinearModel(trie_walk_slope, trie_walk_intercept),
        binsearch=Log2Model(binsearch_coef, binsearch_intercept),
        dict_get_per_get=float(dict_get_per_get),
        overhead_ns=overheads,
    )
