"""Simple entrypoint script for latin_layout_selector."""

from __future__ import annotations

import argparse
from pathlib import Path

import preprocess
import core
import outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict and validate best layout for Latin workloads")
    parser.add_argument("--corpus", type=Path,
                        default=Path("data/sample_corpus.txt"), help="Path to local corpus")
    parser.add_argument("--out", type=Path,
                        default=Path("out"), help="Output directory")
    parser.add_argument("--fast", action="store_true",
                        help="Use coarse grid and smaller workload")
    parser.add_argument("--queries", type=int, default=None,
                        help="Queries per grid point")
    parser.add_argument("--grid-step", type=float,
                        default=None, help="Grid step size for mix sweep")
    parser.add_argument(
        "--zoom-small-prefix",
        action="store_true",
        help="Zoom to small prefix mixes by defaulting r_max to 0.1",
    )
    parser.add_argument("--r-max", type=float, default=None,
                        help="Maximum prefix weight to evaluate on grid")
    parser.add_argument("--p-max", type=float, default=None,
                        help="Maximum point weight to evaluate on grid")
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of workload seeds per grid point (uses seeds 1..N, then averages times)",
    )
    parser.add_argument("--repeat-corpus", type=int,
                        default=10, help="Repeat token stream K times")
    parser.add_argument("--split-que", action="store_true",
                        help="Split enclitic -que into stem + que")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    args = parser.parse_args()

    query_count = args.queries if args.queries is not None else (
        200 if args.fast else 400)
    grid_step = args.grid_step if args.grid_step is not None else (
        0.2 if args.fast else 0.1)
    p_max = args.p_max if args.p_max is not None else 1.0
    if args.r_max is not None:
        r_max = args.r_max
    elif args.zoom_small_prefix:
        r_max = 0.1
    else:
        r_max = 1.0

    try:
        print("[1/7] Loading local corpus...")
        text = preprocess.load_corpus_text(args.corpus)
    except FileNotFoundError:
        print(f"Friendly error: corpus file not found at '{args.corpus}'.")
        print("Tip: pass --corpus PATH or use data/sample_corpus.txt")
        return

    print("[2/7] Tokenizing and preparing counts...")
    token_stream = preprocess.tokenize_text(
        text=text, split_que=args.split_que)
    token_stream = preprocess.repeat_token_stream(
        token_stream, repeat_corpus=args.repeat_corpus)
    # Preprocessing stats used directly by predictors:
    # - token_counts: K_occ(term)
    # - sorted_keys: unique tokens in sorted order
    # - prefix_counts: K_occ(prefix)
    # - prefix_unique_key_counts: K_keys(prefix)
    token_counts = preprocess.build_token_counts(token_stream)
    sorted_keys = sorted(token_counts.keys())
    prefix_counts = preprocess.build_prefix_counts(token_counts)
    prefix_unique_key_counts = preprocess.build_prefix_unique_key_counts(
        token_counts)

    num_total_tokens = len(token_stream)
    vocab_v = len(sorted_keys)

    print("[3/7] Building four layouts (sorted + hash + hash_sorted_keys + trie)...")
    sorted_layout_index = core.build_sorted_layout_index(token_stream)
    hash_layout_index = core.build_hash_layout_index(token_counts)
    hash_sorted_keys_layout_index = core.build_hash_with_sorted_keys_layout_index(
        token_counts)
    trie_layout_index = core.build_trie_index(token_counts)

    print("[4/7] Calibrating primitive costs on this machine...")
    calibration = core.calibrate_primitives(
        fast=args.fast, seed=args.seed, token_counts=token_counts, trie_index=trie_layout_index)

    print("[5/7] Fitting simple cost models...")
    models = core.fit_models(
        calibration=calibration,
        token_counts=token_counts,
        prefix_counts=prefix_counts,
        hash_index=hash_layout_index,
        hash_sorted_keys_index=hash_sorted_keys_layout_index,
        trie_index=trie_layout_index,
        seed=args.seed,
    )

    print("[6/7] Running phase-diagram experiment (predicted vs actual winners)...")
    phase = core.run_phase_experiment(
        sorted_index=sorted_layout_index,
        hash_index=hash_layout_index,
        hash_sorted_keys_index=hash_sorted_keys_layout_index,
        trie_index=trie_layout_index,
        token_counts=token_counts,
        prefix_counts=prefix_counts,
        prefix_unique_key_counts=prefix_unique_key_counts,
        models=models,
        num_total_tokens=num_total_tokens,
        num_vocab=vocab_v,
        query_count=query_count,
        grid_step=grid_step,
        seed=args.seed,
        fast=args.fast,
        p_max=p_max,
        r_max=r_max,
        num_seeds=args.seeds,
    )

    print("[7/7] Saving report and plots...")

    outputs.save_outputs(
        out_dir=args.out,
        corpus_path=args.corpus,
        num_total_tokens=num_total_tokens,
        vocab_v=vocab_v,
        repeat_corpus=args.repeat_corpus,
        calibration=calibration,
        models=models,
        phase=phase,
        query_count=query_count,
        grid_step=grid_step,
        fast=args.fast,
        split_que=args.split_que,
    )

    worst = phase.get("worst_regret_case")
    if worst:
        print(
            "Worst regret case: "
            f"p={worst['p']:.6f}, r={worst['r']:.6f}, kwic={worst['kwic']:.6f}, "
            f"pred={worst['predicted_winner']}, actual={worst['actual_winner']}, "
            f"regret={worst['regret']:.6f}, margin={worst['margin']:.6f}"
        )

    print(f"Done. Report: {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
