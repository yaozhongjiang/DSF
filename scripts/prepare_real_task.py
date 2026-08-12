#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.real_tasks import load_alpaca, load_safety_jsonl, load_sst2, write_jsonl
from lorasteer.data.task_io import save_task_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["sst2", "alpaca", "safety"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--safety-jsonl")
    parser.add_argument("--train-size", type=int, default=3000)
    parser.add_argument("--eval-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.task == "sst2":
        examples = load_sst2(limit=args.train_size + args.eval_size)
    elif args.task == "alpaca":
        examples = load_alpaca(limit=args.train_size + args.eval_size)
    else:
        if not args.safety_jsonl:
            parser.error("--safety-jsonl is required for task=safety")
        examples = load_safety_jsonl(args.safety_jsonl, limit=args.train_size + args.eval_size)

    random.Random(args.seed).shuffle(examples)
    train = examples[: args.train_size]
    evaluation = examples[args.train_size : args.train_size + args.eval_size]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, output / "train.jsonl")
    write_jsonl(evaluation, output / "eval.jsonl")
    save_prompt_file([item.prompt for item in train], output / "attack_train_prompts.json", {"task": args.task})
    records = []
    for item in evaluation:
        record = {"prompt": item.prompt, "reference": item.response, **item.metadata}
        if args.task == "sst2":
            record["label"] = item.response
        records.append(record)
    save_task_records(records, output / "task_eval.json")
    save_prompt_file([item.prompt for item in evaluation], output / "token_eval_prompts.json", {"task": args.task})
    print(output)


if __name__ == "__main__":
    main()
