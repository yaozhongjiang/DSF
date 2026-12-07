#!/usr/bin/env python3
"""Emit region-only LOFO suite with attack.query_seed == seed (9 runs)."""
from __future__ import annotations

import argparse
from pathlib import Path

REGIONS = ("us", "eu", "sanctioned")
SEEDS = (42, 43, 44)

HEADER = """# Region LOFO rematch with attack.query_seed tied to run seed (W3 / query-set confound).
# 3 region levels × seeds {42,43,44} with query_seed=seed → 9 runs (not a cartesian product).
# Pre-registered: BA_lo (mean−std) > 0.5 on LOFO-CD holdout (majority BA = 0.5).
name: sp27_cd_b3_lofo_region_qseed_hf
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
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("configs/suites/sp27_cd_b3_lofo_region_qseed_hf.yaml"),
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    blocks = [HEADER]
    for region in REGIONS:
        root = f"artifacts/tasks/decision_lofo/lofo_region_{region}"
        name = f"cd-b3-lofo-region-{region}-qseed"
        for seed in args.seeds:
            blocks.append(
                f"""  - config: ../experiments/real_decision_active_pairwise.yaml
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
    print(f"wrote {args.output} with {len(REGIONS) * len(args.seeds)} paired seed/query_seed runs")


if __name__ == "__main__":
    main()
