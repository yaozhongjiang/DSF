#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lorasteer.evaluation.statistics import compare_metric_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True, help="per_prompt_metrics.csv for method A")
    parser.add_argument("--right", required=True, help="per_prompt_metrics.csv for method B")
    parser.add_argument("--metrics", nargs="+", default=["top1", "top10_overlap", "centered_mse", "kl"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    left = pd.read_csv(args.left)
    right = pd.read_csv(args.right)
    result = compare_metric_frames(left, right, args.metrics, seed=args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
