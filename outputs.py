"""Output writing helpers: plots, tables, and markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plots
import report
import tables


def ensure_output_dirs(out_dir: Path) -> tuple[Path, Path]:
    plot_dir = out_dir / "plots"
    table_dir = out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    return plot_dir, table_dir


def save_outputs(
    out_dir: Path,
    corpus_path: Path,
    num_total_tokens: int,
    vocab_v: int,
    repeat_corpus: int,
    calibration,
    models,
    phase: dict[str, Any],
    query_count: int,
    grid_step: float,
    fast: bool,
    split_que: bool,
    layout_rows: list[dict[str, Any]] | None = None,
) -> None:
    if layout_rows is None:
        layout_rows = [
            {"code": 0, "name": "sorted"},
            {"code": 1, "name": "hash"},
            {"code": 2, "name": "hash_sorted_keys"},
            {"code": 3, "name": "trie"},
        ]

    plot_dir, table_dir = ensure_output_dirs(out_dir)

    plots.plot_discrete_phase(phase["predicted_map"], phase["p_values"],
                              phase["r_values"], "Predicted Winner Phase", plot_dir / "predicted_phase.png")
    plots.plot_discrete_phase(phase["actual_map"], phase["p_values"],
                              phase["r_values"], "Actual Winner Phase", plot_dir / "actual_phase.png")
    plots.plot_regret_heatmap(
        phase["regret_map"], phase["p_values"], phase["r_values"], plot_dir / "regret_heatmap.png")
    plots.plot_calibration(calibration, plot_dir / "calibration.png")

    grid_fieldnames = [
        "p",
        "r",
        "kwic",
        "predicted_winner",
        "actual_winner",
        "regret",
        "margin",
        "t_sorted_ms",
        "t_hash_ms",
        "t_hash_sorted_keys_ms",
        "t_trie_ms",
        "pred_cost_sorted_ns",
        "pred_cost_hash_ns",
        "pred_cost_hash_sorted_keys_ns",
        "pred_cost_trie_ns",
        "pred_point_cost_sorted_ns",
        "pred_point_cost_hash_ns",
        "pred_point_cost_hash_sorted_keys_ns",
        "pred_point_cost_trie_ns",
        "avg_prefix_unique_matches",
        "avg_prefix_total_occurrences",
        "seed",
    ]

    tables.write_csv(table_dir / "grid_results.csv",
                     phase.get("grid_results_avg", []), grid_fieldnames)
    if phase.get("grid_results_per_seed"):
        tables.write_csv(table_dir / "grid_results_per_seed.csv",
                         phase.get("grid_results_per_seed", []), grid_fieldnames)

    tables.write_phase_matrix_csv(
        table_dir / "phase_actual.csv", phase["actual_map"], phase["p_values"], phase["r_values"])
    tables.write_phase_matrix_csv(table_dir / "phase_predicted.csv",
                                  phase["predicted_map"], phase["p_values"], phase["r_values"])
    tables.write_csv(
        table_dir / "layout_codebook.csv",
        rows=[{"code": int(row["code"]), "layout": str(row["name"])}
              for row in layout_rows],
        fieldnames=["code", "layout"],
    )

    tables.write_calibration_tables(table_dir, calibration)
    tables.write_fitted_params_json(table_dir, models)

    md = report.build_report_markdown(
        corpus_path=corpus_path,
        num_total_tokens=num_total_tokens,
        vocab_v=vocab_v,
        repeat_corpus=repeat_corpus,
        models=models,
        phase=phase,
        query_count=query_count,
        grid_step=grid_step,
        fast=fast,
        split_que=split_que,
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
