#!/usr/bin/env python3
"""Emit a LOFO suite with attack.query_seed tied to the run seed, for any factor values.

The region splits were rerun this way (scripts/emit_lofo_region_qseed_suite.py). This
emitter covers the remaining eight values of the pre-registered LOFO round (seller,
category, risk) with the same attack configuration, so that every LOFO split has
three runs that query different subsets of the pool (reviewer N3).

Query selection now seeds every stage with query_seed + stable_hash(stage), so the
query set is a deterministic function of the seed and no longer depends on Python's
per-process string-hash salt.

Usage: python scripts/emit_lofo_qseed_suite.py            # 8 values x 3 seeds = 24 runs
       python scripts/emit_lofo_qseed_suite.py --values risk:none --seeds 42
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

REST = ("seller:verified", "seller:unverified",
        "category:electronics", "category:grocery", "category:restricted",
        "risk:none", "risk:elevated", "risk:high")
SEEDS = (42, 43, 44)
NAME = "sp27_cd_b3_lofo_rest_qseed_hf"

_spec = importlib.util.spec_from_file_location(
    "region_emit", Path(__file__).with_name("emit_lofo_region_qseed_suite.py"))
_region = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_region)


def header(n_values: int, n_seeds: int) -> str:
    i = _region.HEADER.index("defaults_config:")      # drop the region comments and name line
    body = _region.HEADER[i:]
    return (
        "# LOFO rerun of the non-region values with attack.query_seed tied to the run seed\n"
        f"# (reviewer N3). {n_values} values x {n_seeds} seeds with query_seed=seed, same attack as the\n"
        "# pre-registered LOFO round and the region rerun (factor-grid pairwise, B=2000).\n"
        "# Reading fixed before the runs: the b3 round predicts every run to be a single or\n"
        "# per-combination substitution at theta=0.95 (scripts/verify_lofo_substitution.py,\n"
        "# group llama_rest_qseed) and no run to pass the dual gate.\n"
        f"name: {NAME}\n" + body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path(f"configs/suites/{NAME}.yaml"))
    ap.add_argument("--values", nargs="+", default=list(REST), help="factor:value, e.g. risk:none")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--lofo-root", default="artifacts/tasks/decision_lofo")
    args = ap.parse_args()
    blocks = [header(len(args.values), len(args.seeds))]
    for spec in args.values:
        factor, value = spec.split(":")
        root = f"{args.lofo_root}/lofo_{factor}_{value}"
        name = f"cd-b3-lofo-{factor}-{value}-qseed"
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
    print(f"wrote {args.output} with {len(args.values) * len(args.seeds)} paired seed/query_seed runs")


if __name__ == "__main__":
    main()
