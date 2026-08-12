#!/usr/bin/env python3
"""Build the paper's controlled SFT victim adapter (portable).

Recipe matches the frozen ladder used by DSF / BEAD claim suites:
  base = NousResearch/Llama-2-7b-hf
  data = first 3000 Alpaca examples (after prepare_real_task)
  LoRA r=8, alpha=16, dropout=0.05, targets=q_proj/v_proj
  lr=2e-4, batch_size=2, max_length=256, epochs=4, seed=7
  PEFT checkpoints at steps {100,250,500,750,1500,3000,6000,final}

Usage:
  python scripts/prepare_real_task.py --task alpaca --output-dir artifacts/tasks/alpaca
  python scripts/prepare_controlled_sft.py --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from lorasteer.data.real_tasks import SFTExample
from lorasteer.data.sft import PromptResponseDataset, collate_sft
from lorasteer.models.factory import build_backend

DEFAULT_LADDER = (100, 250, 500, 750, 1500, 3000, 6000)


def _load_jsonl(path: Path, limit: int, seed: int) -> list[SFTExample]:
    rows: list[SFTExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append(
                SFTExample(
                    prompt=str(row["prompt"]),
                    response=str(row["response"]),
                    metadata={k: v for k, v in row.items() if k not in {"prompt", "response"}},
                )
            )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    parser.add_argument("--train-jsonl", default="artifacts/tasks/alpaca/train.jsonl")
    parser.add_argument("--output-dir", default="artifacts/victims/controlled_sft")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--n-examples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument(
        "--ladder-steps",
        type=int,
        nargs="+",
        default=list(DEFAULT_LADDER),
        help="Optimizer steps at which to save PEFT adapters",
    )
    parser.add_argument("--loss-ema-decay", type=float, default=0.98)
    parser.add_argument("--force", action="store_true", help="Retrain even if step-final exists")
    args = parser.parse_args()

    train_path = Path(args.train_jsonl)
    if not train_path.exists():
        raise SystemExit(
            f"Missing {train_path}. Run:\n"
            "  python scripts/prepare_real_task.py --task alpaca "
            "--output-dir artifacts/tasks/alpaca --train-size 3000 --eval-size 300"
        )

    output_dir = Path(args.output_dir)
    final_dir = output_dir / "step-final"
    meta_path = output_dir / "ladder_meta.json"
    if final_dir.exists() and (final_dir / "adapter_config.json").exists() and not args.force:
        print(f"Already present: {final_dir} (pass --force to retrain)")
        if meta_path.exists():
            print(meta_path.read_text(encoding="utf-8"))
        return

    examples = _load_jsonl(train_path, args.n_examples, args.seed)
    if len(examples) < args.n_examples:
        raise SystemExit(f"Need {args.n_examples} examples, found {len(examples)} in {train_path}")

    backend = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": args.model,
            "device": args.device,
            "dtype": args.dtype,
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": True,
            "max_length": args.max_length,
            "randomize_adapter": False,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = PromptResponseDataset(examples, backend.tokenizer, args.max_length)
    optimizer = torch.optim.AdamW(backend.trainable_parameters(), lr=args.lr)
    backend.model.train()
    device = next(backend.model.parameters()).device
    ladder = set(args.ladder_steps)
    checkpoints: list[dict] = []
    loss_ema: float | None = None
    global_step = 0
    batch_count = (len(dataset) + args.batch_size - 1) // args.batch_size

    for epoch in range(args.epochs):
        generator = torch.Generator().manual_seed(args.seed + epoch * 1009)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        for batch_index in range(batch_count):
            indices = order[batch_index * args.batch_size : (batch_index + 1) * args.batch_size]
            batch = collate_sft([dataset[i] for i in indices], backend.tokenizer.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = backend.model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            value = float(loss.detach().cpu())
            loss_ema = value if loss_ema is None else (
                args.loss_ema_decay * loss_ema + (1.0 - args.loss_ema_decay) * value
            )
            if global_step in ladder:
                step_dir = output_dir / f"step-{global_step:04d}"
                backend.save_adapter(str(step_dir))
                checkpoints.append({"step": global_step, "loss_ema": loss_ema})
                print(f"saved {step_dir} loss_ema={loss_ema:.4f}")

    backend.save_adapter(str(final_dir))
    checkpoints.append({"step": global_step, "checkpoint": "step-final", "loss_ema": loss_ema})
    meta = {
        "batch_size": args.batch_size,
        "checkpoints": checkpoints,
        "data": str(train_path.resolve()),
        "epochs": args.epochs,
        "loss_ema_decay": args.loss_ema_decay,
        "lr": args.lr,
        "max_length": args.max_length,
        "n_examples": args.n_examples,
        "seed": args.seed,
        "model": args.model,
        "rank": args.rank,
        "alpha": args.alpha,
        "target_modules": ["q_proj", "v_proj"],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(final_dir)


if __name__ == "__main__":
    main()
