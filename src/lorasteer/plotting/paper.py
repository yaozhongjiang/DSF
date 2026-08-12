from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_budget(frame: pd.DataFrame, output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for method, group in frame.groupby("method"):
        ordered = group.sort_values("budget")
        ax.plot(ordered["budget"], ordered["top10_overlap"], marker="o", label=method)
    ax.set_xlabel("Victim calls")
    ax.set_ylabel("Top-10 overlap")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_frontier(frame: pd.DataFrame, output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for _, row in frame.iterrows():
        ax.scatter(row["raw_mse"], row["top10_overlap"])
        ax.annotate(row["method"], (row["raw_mse"], row["top10_overlap"]), fontsize=8)
    ax.set_xlabel("Raw score MSE (lower is better)")
    ax.set_ylabel("Top-10 overlap")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_probe_allocation(frame: pd.DataFrame, output: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ordered = frame.sort_values("probe_budget")
    ax.plot(ordered["probe_budget"], ordered["top10_overlap"], marker="o", label="Top-10")
    ax.set_xlabel("Probe calls (total budget fixed)")
    ax.set_ylabel("Top-10 overlap")
    second = ax.twinx()
    second.plot(ordered["probe_budget"], ordered["attack_seconds"], marker="s", linestyle="--", label="Time")
    second.set_ylabel("Wall-clock seconds")
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
