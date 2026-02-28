"""Phase experiment: compare predicted vs measured winners over workload mixes."""

from __future__ import annotations

from typing import Any

import numpy as np

import cost_models
from timing import time_layout_total_ns
from workloads import Query, generate_workload


def _winner_label(times: list[float]) -> int:
    return int(np.argmin(np.array(times, dtype=float)))


def _winner_label_pred_with_tiebreak(predicted_times: list[float]) -> int:
    hash_time = predicted_times[1]
    hash_sorted_keys_time = predicted_times[2]
    denom = max(min(hash_time, hash_sorted_keys_time), 1.0)
    if abs(hash_time - hash_sorted_keys_time) <= 0.005 * denom:
        predicted_times[1] = hash_time + 1e-6
    return _winner_label(predicted_times)


def _regret(pred_choice: int, times: list[float]) -> float:
    best = float(min(times))
    chosen = float(times[pred_choice])
    if best <= 0:
        return 0.0
    return max(0.0, (chosen - best) / best)


def _build_grid_row(
    p: float,
    r: float,
    k: float,
    pred_winner: int,
    act_winner: int,
    regret_value: float,
    margin: float,
    act: dict[str, float],
    pred: dict[str, float],
    pred_point: dict[str, float],
    avg_prefix_unique_matches: float,
    avg_prefix_total_occurrences: float,
    seed_value: int | str,
    code_to_name: dict[int, str],
) -> dict[str, Any]:
    return {
        "p": float(p),
        "r": float(r),
        "kwic": float(k),
        "predicted_winner": code_to_name.get(int(pred_winner), "unknown"),
        "actual_winner": code_to_name.get(int(act_winner), "unknown"),
        "regret": float(regret_value),
        "margin": float(margin),
        "t_sorted_ms": float(act["sorted"] / 1_000_000.0),
        "t_hash_ms": float(act["hash"] / 1_000_000.0),
        "t_hash_sorted_keys_ms": float(act["hash_sorted_keys"] / 1_000_000.0),
        "t_trie_ms": float(act["trie"] / 1_000_000.0),
        "pred_cost_sorted_ns": float(pred["sorted"]),
        "pred_cost_hash_ns": float(pred["hash"]),
        "pred_cost_hash_sorted_keys_ns": float(pred["hash_sorted_keys"]),
        "pred_cost_trie_ns": float(pred["trie"]),
        "pred_point_cost_sorted_ns": float(pred_point["sorted"]),
        "pred_point_cost_hash_ns": float(pred_point["hash"]),
        "pred_point_cost_hash_sorted_keys_ns": float(pred_point["hash_sorted_keys"]),
        "pred_point_cost_trie_ns": float(pred_point["trie"]),
        "avg_prefix_unique_matches": float(avg_prefix_unique_matches),
        "avg_prefix_total_occurrences": float(avg_prefix_total_occurrences),
        "seed": seed_value,
    }


def run(
    sorted_index,
    hash_index,
    hash_sorted_keys_index,
    trie_index,
    token_counts: dict[str, int],
    prefix_counts: dict[str, int],
    prefix_unique_key_counts: dict[str, int],
    code_to_name: dict[int, str],
    layouts: dict[str, Any],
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

) -> dict[str, Any]:

    # set up p and r grid values, and maps to hold results
    p_values = np.round(np.arange(0.0, p_max + 1e-9, grid_step), 4)
    r_values = np.round(np.arange(0.0, r_max + 1e-9, grid_step), 4)
    predicted_map = np.full((len(p_values), len(r_values)), np.nan)
    actual_map = np.full((len(p_values), len(r_values)), np.nan)
    regret_map = np.full((len(p_values), len(r_values)), np.nan)

    valid_points = 0
    correct_points = 0
    regrets: list[float] = []
    margins: list[float] = []
    grid_results_avg: list[dict[str, Any]] = []
    grid_results_per_seed: list[dict[str, Any]] = []

    block_repeats = 2 if fast else 3
    layout_indexes = {
        "sorted": sorted_index,
        "hash": hash_index,
        "hash_sorted_keys": hash_sorted_keys_index,
        "trie": trie_index,
    }

    predict_total = {
        "sorted": lambda workload: cost_models.predict_sorted_total_ns(
            workload, models, num_total_tokens, token_counts, prefix_counts
        ),
        "hash": lambda workload: cost_models.predict_hash_total_ns(
            workload, models, num_vocab, token_counts, prefix_counts
        ),
        "hash_sorted_keys": lambda workload: cost_models.predict_hash_sorted_keys_total_ns(
            workload,
            models,
            num_vocab,
            token_counts,
            prefix_counts,
            prefix_unique_key_counts,
        ),
        "trie": lambda workload: cost_models.predict_trie_total_ns(
            workload, models, token_counts, prefix_counts
        ),
    }

    for i, p in enumerate(p_values):
        for j, r in enumerate(r_values):
            if p + r > 1.0 + 1e-9:
                continue

            k = 1.0 - p - r
            mix = (p, r, k)
            predicted_runs = {k: [] for k in layouts}
            actual_runs = {k: [] for k in layouts}
            point_cost_runs = {k: [] for k in layouts}
            avg_prefix_unique_matches_by_seed: list[float] = []
            avg_prefix_total_occurrences_by_seed: list[float] = []

            seed_ids = [int(seed) + s for s in range(num_seeds)]
            for seed_id in seed_ids:
                workload = generate_workload(
                    query_count=query_count,
                    mix=mix,
                    token_counts=token_counts,
                    prefix_counts=prefix_counts,
                    seed=seed_id,
                )

                point_costs = cost_models.predicted_point_costs_ns_per_query(
                    workload=workload,
                    models=models,
                    num_total_tokens=num_total_tokens,
                    token_counts=token_counts,
                )

                prefix_terms = [
                    query.term for query in workload if query.qtype == "prefix"]
                if prefix_terms:
                    avg_prefix_unique_matches = float(np.mean(np.array(
                        [prefix_unique_key_counts.get(term, 0) for term in prefix_terms], dtype=float)))
                    avg_prefix_total_occurrences = float(np.mean(
                        np.array([prefix_counts.get(term, 0) for term in prefix_terms], dtype=float)))
                else:
                    avg_prefix_unique_matches = 0.0
                    avg_prefix_total_occurrences = 0.0

                for name, layout in layouts.items():
                    predicted_runs[name].append(predict_total[name](workload))
                    actual_runs[name].append(
                        time_layout_total_ns(
                            layout,
                            layout_indexes[name],
                            workload,
                            repeats=block_repeats,
                        )
                    )
                    point_cost_runs[name].append(float(point_costs[name]))

                avg_prefix_unique_matches_by_seed.append(
                    avg_prefix_unique_matches)
                avg_prefix_total_occurrences_by_seed.append(
                    avg_prefix_total_occurrences)

                predicted_single = {
                    name: predicted_runs[name][-1] for name in layouts}
                actual_single = {
                    name: actual_runs[name][-1] for name in layouts}
                point_single = {
                    name: point_cost_runs[name][-1] for name in layouts}

                predicted_times_single = [
                    predicted_single[name] for name in layouts]
                actual_times_single = [actual_single[name] for name in layouts]
                predicted_winner_single = _winner_label_pred_with_tiebreak(
                    predicted_times_single)
                actual_winner_single = _winner_label(actual_times_single)
                regret_single = _regret(
                    predicted_winner_single, actual_times_single)
                ordered_single = sorted(actual_times_single)
                denom_single = ordered_single[0]
                margin_single = (
                    ordered_single[1] - ordered_single[0]) / denom_single if denom_single > 0 else 0.0

                grid_results_per_seed.append(
                    _build_grid_row(
                        p=float(p),
                        r=float(r),
                        k=float(k),
                        pred_winner=predicted_winner_single,
                        act_winner=actual_winner_single,
                        regret_value=regret_single,
                        margin=margin_single,
                        act=actual_single,
                        pred=predicted_single,
                        pred_point=point_single,
                        avg_prefix_unique_matches=avg_prefix_unique_matches,
                        avg_prefix_total_occurrences=avg_prefix_total_occurrences,
                        seed_value=int(seed_id),
                        code_to_name=code_to_name,
                    )
                )

            predicted_avg = {name: float(
                np.mean(np.array(predicted_runs[name], dtype=float))) for name in layouts}
            actual_avg = {name: float(
                np.mean(np.array(actual_runs[name], dtype=float))) for name in layouts}
            point_avg = {name: float(np.mean(
                np.array(point_cost_runs[name], dtype=float))) for name in layouts}
            prefix_unique_matches_grid_avg = float(
                np.mean(np.array(avg_prefix_unique_matches_by_seed, dtype=float)))
            prefix_total_occurrences_grid_avg = float(
                np.mean(np.array(avg_prefix_total_occurrences_by_seed, dtype=float)))

            predicted_avg_times = [predicted_avg[name] for name in layouts]
            actual_avg_times = [actual_avg[name] for name in layouts]
            predicted_winner = _winner_label_pred_with_tiebreak(
                predicted_avg_times)
            actual_winner = _winner_label(actual_avg_times)

            regret_value = _regret(predicted_winner, actual_avg_times)
            ordered = sorted(actual_avg_times)
            denom = ordered[0]
            margin = (ordered[1] - ordered[0]) / denom if denom > 0 else 0.0

            predicted_map[i, j] = float(predicted_winner)
            actual_map[i, j] = float(actual_winner)
            regret_map[i, j] = float(regret_value)

            grid_results_avg.append(
                _build_grid_row(
                    p=float(p),
                    r=float(r),
                    k=float(k),
                    pred_winner=predicted_winner,
                    act_winner=actual_winner,
                    regret_value=regret_value,
                    margin=margin,
                    act=actual_avg,
                    pred=predicted_avg,
                    pred_point=point_avg,
                    avg_prefix_unique_matches=prefix_unique_matches_grid_avg,
                    avg_prefix_total_occurrences=prefix_total_occurrences_grid_avg,
                    seed_value="avg",
                    code_to_name=code_to_name,
                )
            )

            valid_points += 1
            if predicted_winner == actual_winner:
                correct_points += 1
            regrets.append(regret_value)
            margins.append(margin)

    winner_accuracy = 100.0 * correct_points / \
        valid_points if valid_points else float("nan")
    avg_regret = float(np.mean(np.array(regrets, dtype=float))
                       ) if regrets else float("nan")
    median_margin = float(
        np.median(np.array(margins, dtype=float))) if margins else float("nan")
    min_margin = float(np.min(np.array(margins, dtype=float))
                       ) if margins else float("nan")
    small_margin_points = int(sum(1 for value in margins if value < 0.05))
    worst_case = max(grid_results_avg, key=lambda row: float(
        row["regret"])) if grid_results_avg else None

    return {
        "p_values": p_values,
        "r_values": r_values,
        "predicted_map": predicted_map,
        "actual_map": actual_map,
        "regret_map": regret_map,
        "winner_accuracy": winner_accuracy,
        "avg_regret": avg_regret,
        "median_margin": median_margin,
        "min_margin": min_margin,
        "small_margin_points": small_margin_points,
        "grid_results_avg": grid_results_avg,
        "grid_results_per_seed": grid_results_per_seed,
        "worst_regret_case": worst_case,
        "valid_points": valid_points,
        "num_seeds": num_seeds,
        "p_max": p_max,
        "r_max": r_max,
    }
