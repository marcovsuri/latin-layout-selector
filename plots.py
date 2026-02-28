"""Plot helpers for latin_layout_selector."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_discrete_phase(arr: np.ndarray, p_values: np.ndarray, r_values: np.ndarray, title: str, path: Path) -> None:
    masked = np.ma.masked_invalid(arr)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(masked.T, origin="lower",
                   interpolation="nearest", cmap="tab10", vmin=0, vmax=3)

    ax.set_title(title)
    ax.set_xlabel("point weight (p)")
    ax.set_ylabel("prefix weight (r)")

    x_ticks = np.linspace(0, len(p_values) - 1,
                          min(6, len(p_values))).astype(int)
    y_ticks = np.linspace(0, len(r_values) - 1,
                          min(6, len(r_values))).astype(int)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels([f"{p_values[i]:.1f}" for i in x_ticks])
    ax.set_yticklabels([f"{r_values[j]:.1f}" for j in y_ticks])

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(["sorted", "hash", "hash_sorted_keys", "trie"])

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_regret_heatmap(arr: np.ndarray, p_values: np.ndarray, r_values: np.ndarray, path: Path) -> None:
    masked = np.ma.masked_invalid(arr)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(masked.T, origin="lower",
                   interpolation="nearest", cmap="YlOrRd")

    ax.set_title("Regret Heatmap")
    ax.set_xlabel("point weight (p)")
    ax.set_ylabel("prefix weight (r)")

    x_ticks = np.linspace(0, len(p_values) - 1,
                          min(6, len(p_values))).astype(int)
    y_ticks = np.linspace(0, len(r_values) - 1,
                          min(6, len(r_values))).astype(int)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels([f"{p_values[i]:.1f}" for i in x_ticks])
    ax.set_yticklabels([f"{r_values[j]:.1f}" for j in y_ticks])

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="regret")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_calibration(calibration, plot_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    x_scan = sorted(calibration.scan_ns.keys())
    y_scan = [calibration.scan_ns[n] for n in x_scan]
    axes[0].plot(x_scan, y_scan, marker="o")
    axes[0].set_title("scan_cost")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("median ns")

    x_bin = sorted(calibration.binsearch_ns.keys())
    y_bin = [calibration.binsearch_ns[n] for n in x_bin]
    axes[1].plot(x_bin, y_bin, marker="o", color="tab:orange")
    axes[1].set_title("binsearch_cost")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("median ns/lookup")

    x_dict = sorted(calibration.dict_get_ns.keys())
    y_dict = [calibration.dict_get_ns[n] for n in x_dict]
    axes[2].plot(x_dict, y_dict, marker="o", color="tab:green")
    axes[2].set_title("dict_get_cost")
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("median ns")

    x_kwic = sorted(calibration.kwic_touch_ns.keys())
    y_kwic = [calibration.kwic_touch_ns[n] for n in x_kwic]
    axes[3].plot(x_kwic, y_kwic, marker="o", color="tab:red")
    axes[3].set_title("kwic_touch_cost")
    axes[3].set_xlabel("M")
    axes[3].set_ylabel("median ns")

    x_tuple = sorted(calibration.scan_tuple_ns.keys())
    y_tuple = [calibration.scan_tuple_ns[n] for n in x_tuple]
    axes[4].plot(x_tuple, y_tuple, marker="o", color="tab:purple")
    axes[4].set_title("scan_tuple_cost")
    axes[4].set_xlabel("K")
    axes[4].set_ylabel("median ns")

    x_trie = sorted(calibration.trie_walk_ns.keys())
    y_trie = [calibration.trie_walk_ns[n] for n in x_trie]
    axes[5].plot(x_trie, y_trie, marker="o", color="tab:brown")
    axes[5].set_title("trie_walk_cost")
    axes[5].set_xlabel("L")
    axes[5].set_ylabel("median ns/walk")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
