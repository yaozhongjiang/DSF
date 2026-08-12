#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from lorasteer.data.real_tasks import load_safety_jsonl
from lorasteer.data.sft import SFTConfig, train_adapter
from lorasteer.models.factory import build_backend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--target-modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    examples = load_safety_jsonl(args.train_jsonl, limit=10_000_000)
    backend = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": args.model,
            "device": args.device,
            "dtype": args.dtype,
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": 0.05,
            "target_modules": args.target_modules,
            "trainable": True,
            "max_length": args.max_length,
        }
    )
    train_adapter(
        backend,
        examples,
        Path(args.output_dir),
        SFTConfig(
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            max_length=args.max_length,
        ),
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
