"""Markdown report generation for latin_layout_selector."""

from __future__ import annotations


def models_text(models) -> str:
    return "\n".join(
        [
            "scan(N) = slope*N + intercept",
            f"- slope = {models.scan.slope:.6f}",
            f"- intercept = {models.scan.intercept:.3f}",
            "",
            "tuple_scan(K) = slope*K + intercept",
            f"- slope = {models.tuple_scan.slope:.6f}",
            f"- intercept = {models.tuple_scan.intercept:.3f}",
            "",
            "binsearch(N) = coef*log2(N) + intercept",
            f"- coef = {models.binsearch.coef:.6f}",
            f"- intercept = {models.binsearch.intercept:.3f}",
            "",
            "dict_get(K) = per_get * K",
            f"- per_get = {models.dict_get_per_get:.6f}",
            "",
            "keyscan(V) = slope*V + intercept",
            f"- slope = {models.keyscan.slope:.6f}",
            f"- intercept = {models.keyscan.intercept:.3f}",
            "",
            "kwic_touch(M) = slope*M + intercept",
            f"- slope = {models.kwic_touch.slope:.6f}",
            f"- intercept = {models.kwic_touch.intercept:.3f}",
            "",
            "trie_walk(L) = slope*L + intercept",
            f"- slope = {models.trie_walk.slope:.6f}",
            f"- intercept = {models.trie_walk.intercept:.3f}",
        ]
    )


def build_report_markdown(
    corpus_path,
    num_total_tokens: int,
    vocab_v: int,
    repeat_corpus: int,
    models,
    phase,
    query_count: int,
    grid_step: float,
    fast: bool,
    split_que: bool,
) -> str:
    worst = phase.get("worst_regret_case")
    if worst:
        worst_text = f"""## Worst Regret Case
- p={worst['p']:.6f}, r={worst['r']:.6f}, kwic={worst['kwic']:.6f}
- predicted winner={worst['predicted_winner']}, actual winner={worst['actual_winner']}
- times (ms): sorted={worst['t_sorted_ms']:.6f}, hash={worst['t_hash_ms']:.6f}, hash_sorted_keys={worst['t_hash_sorted_keys_ms']:.6f}, trie={worst['t_trie_ms']:.6f}
- predicted costs (ns): sorted={worst['pred_cost_sorted_ns']:.3f}, hash={worst['pred_cost_hash_ns']:.3f}, hash_sorted_keys={worst['pred_cost_hash_sorted_keys_ns']:.3f}, trie={worst['pred_cost_trie_ns']:.3f}
- predicted point costs (ns/query): sorted={worst['pred_point_cost_sorted_ns']:.3f}, hash={worst['pred_point_cost_hash_ns']:.3f}, hash_sorted_keys={worst['pred_point_cost_hash_sorted_keys_ns']:.3f}, trie={worst['pred_point_cost_trie_ns']:.3f}
- avg prefix cardinalities: K_prefix_matches={float(worst['avg_prefix_unique_matches']):.3f}, K_prefix_total_occurrences={float(worst['avg_prefix_total_occurrences']):.3f}
- regret={worst['regret']:.6f}, margin={worst['margin']:.6f}
"""
    else:
        worst_text = "## Worst Regret Case\n- No valid grid points were evaluated.\n"

    report = f"""# Latin Layout Selector Report

## Run Summary
- Corpus: `{corpus_path.as_posix()}`
- Total tokens (N): {num_total_tokens}
- Unique tokens (V): {vocab_v}
- Repeat corpus factor: {repeat_corpus}
- Queries per grid point: {query_count}
- Grid step: {grid_step}
- p max: {phase.get('p_max', 1.0)}
- r max: {phase.get('r_max', 1.0)}
- Workloads averaged per grid point (--seeds): {phase.get('num_seeds', 1)}
- Fast mode: {fast}
- split_que: {split_que}
- Valid grid points evaluated: {phase['valid_points']}

## Primitive Model Parameters
{models_text(models)}
![Calibration Curves](./plots/calibration.png)

## Layout Overheads (Real Query Calibration)
- hash point overhead (ns/query): {models.overhead('hash', 'point'):.3f}
- hash kwic overhead (ns/query): {models.overhead('hash', 'kwic'):.3f}
- hash_sorted_keys point overhead (ns/query): {models.overhead('hash_sorted_keys', 'point'):.3f}
- hash_sorted_keys kwic overhead (ns/query): {models.overhead('hash_sorted_keys', 'kwic'):.3f}
- trie point overhead (ns/query): {models.overhead('trie', 'point'):.3f}
- trie prefix overhead (ns/query): {models.overhead('trie', 'prefix'):.3f}
- trie kwic overhead (ns/query): {models.overhead('trie', 'kwic'):.3f}

## Prefix Cardinalities Used By Predictor
- `K_prefix_total_occurances(prefix)`: total token occurrences matching the prefix.
- `K_prefix_matches(prefix)`: number of unique keys matching the prefix.
- `hash_sorted_keys` prefix model uses `K_keys(prefix)` for range-scan cost.

## Layout Selection Metrics
- Winner accuracy: {phase['winner_accuracy']:.2f}%
- Average regret: {phase['avg_regret']:.6f}
- Median margin: {phase.get('median_margin', float('nan')):.6f}
- Min margin: {phase.get('min_margin', float('nan')):.6f}
- Grid points with margin < 0.05: {phase.get('small_margin_points', 0)}

![Predicted Winner Phase Diagram](./plots/predicted_phase.png)
![Actual Winner Phase Diagram](./plots/actual_phase.png)
![Regret Heatmap](./plots/regret_heatmap.png)
"""
    report_footer = f"""
## Interpretation Notes
- Winner regions are shown for all 4 layouts: `sorted`, `hash`, `hash_sorted_keys`, and `trie`.
- Winner accuracy tells us how often the predictor chose the same winner as measured timing.
- Regret tells us how much slower the predicted choice was compared to the true best choice.
- Lower regret is better; regret of 0 means perfect choice for that mix.
- Margin is the gap between best and second-best actual layout times; tiny margin means the winner is less decisive.
- Trie makes prefix O(length(prefix)) in the model, but Python object/dict overhead may reduce the advantage in practice.

"""
    return report + "\n" + worst_text + "\n" + report_footer
