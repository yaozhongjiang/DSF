#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from lorasteer.plotting.paper import plot_budget, plot_frontier, plot_probe_allocation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--figure-dir", required=True)
    args = parser.parse_args()
    root = Path(args.output_root)
    figure_dir = Path(args.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for metrics_path in root.glob("*/metrics.json"):
        config_path = metrics_path.parent / "config.resolved.yaml"
        if not config_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        config = yaml.safe_load(config_path.read_text())
        rows.append(
            {
                "method": config["attack"]["method"],
                "budget": config["attack"]["total_budget"],
                "probe_budget": config["attack"]["probe_budget"],
                "seed": config.get("seed", 0),
                **metrics,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("No completed metrics found")
    aggregate = frame.groupby(["method", "budget", "probe_budget"], as_index=False).mean(numeric_only=True)
    budget = aggregate[aggregate["method"].isin(["lora_steer", "lora_steer_spwr", "kd_pairwise"])]
    plot_budget(budget, figure_dir / "budget.pdf")
    frontier = aggregate[aggregate["budget"] == 2000].groupby("method", as_index=False).mean(numeric_only=True)
    plot_frontier(frontier, figure_dir / "frontier.pdf")
    probe = aggregate[aggregate["method"] == "lora_steer"].groupby("probe_budget", as_index=False).mean(numeric_only=True)
    plot_probe_allocation(probe, figure_dir / "probe_allocation.pdf")
    aggregate.to_csv(figure_dir / "paper_aggregate.csv", index=False)


if __name__ == "__main__":
    main()
