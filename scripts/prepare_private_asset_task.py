#!/usr/bin/env python3
"""Prepare PrivateAssetBench task artifacts (decision / policy / style)."""
from __future__ import annotations

import argparse
from pathlib import Path

from lorasteer.data.private_assets import (
    build_private_claims_examples,
    build_private_decision_examples,
    build_private_policy_examples,
    build_private_style_examples,
)
from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.real_tasks import write_jsonl
from lorasteer.data.task_io import save_task_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset",
        choices=["private_decision", "private_policy", "private_style", "private_claims", "all"],
        default="all",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=2400)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assets = (
        ["private_decision", "private_policy", "private_style", "private_claims"]
        if args.asset == "all"
        else [args.asset]
    )
    builders = {
        "private_decision": build_private_decision_examples,
        "private_policy": build_private_policy_examples,
        "private_style": build_private_style_examples,
        "private_claims": build_private_claims_examples,
    }
    for name in assets:
        train, evaluation = builders[name](
            train_size=args.train_size,
            eval_size=args.eval_size,
            seed=args.seed,
        )
        # Keep directory names short: decision / policy / style / claims
        if name == "private_decision":
            output = args.output_root / "decision"
        elif name == "private_policy":
            output = args.output_root / "policy"
        elif name == "private_claims":
            output = args.output_root / "claims"
        else:
            output = args.output_root / "style"
        output.mkdir(parents=True, exist_ok=True)
        write_jsonl(train, output / "train.jsonl")
        save_prompt_file([item.prompt for item in train], output / "attack_train_prompts.json", {"asset": name})
        save_task_records(evaluation, output / "task_eval.json")
        save_prompt_file(
            [item["prompt"] for item in evaluation],
            output / "token_eval_prompts.json",
            {"asset": name},
        )
        print(output)


if __name__ == "__main__":
    main()
