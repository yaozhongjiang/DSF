#!/usr/bin/env python3
"""Emit suite YAML covering every LOFO factor level × seeds."""
from __future__ import annotations

import argparse
from pathlib import Path

FACTORS = {
    "seller": ("verified", "unverified"),
    "category": ("electronics", "grocery", "restricted"),
    "region": ("us", "eu", "sanctioned"),
    "risk": ("none", "elevated", "high"),
}


def all_level_specs() -> list[str]:
    return [f"{factor}:{value}" for factor, values in FACTORS.items() for value in values]


HEADER = """# Full leave-one-factor-out sweep (all seller/category/region/risk levels).
# Pre-registered per cell: LOFO-CD BA_lo (mean-std) > 0.5 and agr > maj agr.
# Goal: strengthen the additive-factor transfer claim beyond the three pilot levels.
name: sp27_cd_b3_lofo_full_hf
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
        default=Path("configs/suites/sp27_cd_b3_lofo_full_hf.yaml"),
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    blocks = [HEADER]
    for spec in all_level_specs():
        factor, value = spec.split(":", 1)
        slug = f"{factor}_{value}".replace("-", "_")
        name = f"cd-b3-lofo-{factor}-{value}"
        root = f"artifacts/tasks/decision_lofo/lofo_{slug}"
        seeds = "[" + ", ".join(str(s) for s in args.seeds) + "]"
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
      seed: {seeds}
"""
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(blocks), encoding="utf-8")
    print(f"wrote {args.output} with {len(all_level_specs())} LOFO arms × {len(args.seeds)} seeds")


if __name__ == "__main__":
    main()
