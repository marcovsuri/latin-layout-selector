"""Table/JSON export helpers for latin_layout_selector."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_phase_matrix_csv(path: Path, matrix: np.ndarray, p_values: np.ndarray, r_values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["r\\p"] + [f"{float(p):.6f}" for p in p_values])
        for j, r in enumerate(r_values):
            row: list[Any] = [f"{float(r):.6f}"]
            for i, _p in enumerate(p_values):
                value = matrix[i, j]
                row.append("") if np.isnan(value) else row.append(int(value))
            writer.writerow(row)


def write_calibration_tables(table_dir: Path, calibration) -> None:
    write_csv(
        table_dir / "calib_scan.csv",
        rows=[{"N": int(n), "median_ns": float(calibration.scan_ns[n])}
              for n in sorted(calibration.scan_ns)],
        fieldnames=["N", "median_ns"],
    )
    write_csv(
        table_dir / "calib_binsearch.csv",
        rows=[{"N": int(n), "median_ns": float(calibration.binsearch_ns[n])}
              for n in sorted(calibration.binsearch_ns)],
        fieldnames=["N", "median_ns"],
    )
    write_csv(
        table_dir / "calib_dict_get.csv",
        rows=[{"K": int(k), "median_ns": float(calibration.dict_get_ns[k])}
              for k in sorted(calibration.dict_get_ns)],
        fieldnames=["K", "median_ns"],
    )
    write_csv(
        table_dir / "calib_keyscan_prefix.csv",
        rows=[{"V": int(v), "median_ns": float(calibration.keyscan_prefix_ns[v])}
              for v in sorted(calibration.keyscan_prefix_ns)],
        fieldnames=["V", "median_ns"],
    )
    write_csv(
        table_dir / "calib_kwic_touch.csv",
        rows=[{"M": int(m), "median_ns": float(calibration.kwic_touch_ns[m])}
              for m in sorted(calibration.kwic_touch_ns)],
        fieldnames=["M", "median_ns"],
    )
    write_csv(
        table_dir / "calib_scan_tuple.csv",
        rows=[{"K": int(k), "median_ns": float(calibration.scan_tuple_ns[k])}
              for k in sorted(calibration.scan_tuple_ns)],
        fieldnames=["K", "median_ns"],
    )
    write_csv(
        table_dir / "calib_trie_walk.csv",
        rows=[{"L": int(l), "median_ns": float(calibration.trie_walk_ns[l])}
              for l in sorted(calibration.trie_walk_ns)],
        fieldnames=["L", "median_ns"],
    )


def write_fitted_params_json(table_dir: Path, models) -> None:
    params = {
        "scan": {
            "slope": float(models.scan.slope),
            "intercept": float(models.scan.intercept),
        },
        "tuple_scan": {
            "slope": float(models.tuple_scan.slope),
            "intercept": float(models.tuple_scan.intercept),
        },
        "binsearch_log2": {
            "coef": float(models.binsearch.coef),
            "intercept": float(models.binsearch.intercept),
        },
        "keyscan": {
            "slope": float(models.keyscan.slope),
            "intercept": float(models.keyscan.intercept),
        },
        "kwic_touch": {
            "slope": float(models.kwic_touch.slope),
            "intercept": float(models.kwic_touch.intercept),
        },
        "trie_walk": {
            "slope": float(models.trie_walk.slope),
            "intercept": float(models.trie_walk.intercept),
        },
        "primitives": {
            "dict_get": {
                "per_get": float(models.dict_get_per_get),
            }
        },
        "overhead_ns": models.overhead_ns,
    }
    (table_dir / "fitted_params.json").write_text(json.dumps(params,
                                                             indent=2), encoding="utf-8")
