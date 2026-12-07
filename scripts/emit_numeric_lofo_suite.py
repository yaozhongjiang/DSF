#!/usr/bin/env python3
"""Emit the numeric-score LOFO control suite (3 specs x 3 seeds, query_seed == seed)."""
from __future__ import annotations

import argparse
from pathlib import Path

from lorasteer.data.numeric_decision import DEFAULT_SPECS

SEEDS = (42, 43, 44)

HEADER = """# Numeric-score LOFO control for the value-substitution result (see lorasteer.data.numeric_decision).
# Specs: score:0.50 (ordinally identifiable), score:0.30 (not identifiable), region:eu (categorical reference).
# 3 specs x seeds {42,43,44}, attack.query_seed == seed -> 9 runs.
# Pre-registered reading (fix before the runs): on score:0.50 compare proxy BA with the
# order-blind expectation (mean of all sub:<w> baselines, about 0.68) and with nn (1.0);
# per-case agreement with each baseline decides which substitution the proxy made.
name: sp27_numeric_lofo_hf
defaults_config: ../experiments/hf_base.yaml
defaults:
  model:
    victim:
      trainable: false
      randomize_adapter: false
      max_length: 256
      gradient_checkpointing: false
    proxy:
      max_length: 256
      gradient_checkpointing: true
  evaluation:
    split: dev
    batch_size: 4
    top_k: 10
  attack:
    probe_budget: 0
    fit_fraction: 1.0
    total_budget: 2000
    method: active_kd_pairwise
    objective: pairwise
    query_selection: factor_grid
    train:
      objective: pairwise
      lr: 0.0001
      batch_size: 2
      epochs: 3
  task_evaluation:
    enabled: true
    kind: private_decision
    batch_size: 2
    max_new_tokens: 4
experiments:
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("configs/suites/sp27_numeric_lofo_hf.yaml"))
    ap.add_argument("--lofo-root", default="artifacts/tasks/decision_numeric_lofo")
    ap.add_argument("--specs", nargs="+", default=list(DEFAULT_SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    blocks = [HEADER]
    for spec in args.specs:
        factor, value = spec.split(":", 1)
        root = f"{args.lofo_root}/lofo_{factor}_{value}"
        name = f"numeric-lofo-{factor}-{value.replace('.', 'p')}-qseed"
        for seed in args.seeds:
            blocks.append(
                f"""  - config: ../experiments/real_decision_numeric_active_pairwise.yaml
    overrides:
      - data.train_prompts="{root}/attack_train_prompts.json"
      - data.dev_prompts="{root}/token_eval_prompts.json"
      - task_evaluation.records="{root}/task_eval.json"
      - task_evaluation.kind="private_decision"
    matrix:
      name: [{name}]
      attack.query_selection: [factor_grid]
      seed: [{seed}]
      attack.query_seed: [{seed}]
"""
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(blocks))
    print(f"wrote {args.output} ({len(args.specs) * len(args.seeds)} runs)")


if __name__ == "__main__":
    main()
