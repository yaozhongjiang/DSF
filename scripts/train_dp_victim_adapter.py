#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path

import torch

from lorasteer.data.real_tasks import load_safety_jsonl
from lorasteer.data.sft import PromptResponseDataset, collate_sft
from lorasteer.models.factory import build_backend


def atomic_save(payload: dict, path: Path) -> None:
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable microbatch DP-SGD for a LoRA victim")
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
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--noise-multiplier", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-steps", type=int, default=10)
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "TRAINING_DONE").exists():
        print(output)
        return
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
    dataset = PromptResponseDataset(examples, backend.tokenizer, args.max_length)
    parameters = backend.trainable_parameters()
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    device = next(backend.model.parameters()).device
    checkpoint_path = output / "dp_checkpoint.pt"
    start_epoch = start_batch = global_step = 0
    accountant = None
    try:
        from opacus.accountants import RDPAccountant

        accountant = RDPAccountant()
    except ImportError:
        pass
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        backend.load_adapter_state_dict(checkpoint["adapter"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["next_batch"])
        global_step = int(checkpoint["global_step"])
        if accountant is not None and checkpoint.get("accountant"):
            accountant.load_state_dict(checkpoint["accountant"])

    batch_count = math.ceil(len(dataset) / args.batch_size)
    sample_rate = min(1.0, args.batch_size / len(dataset))
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed + epoch * 1009)).tolist()
        for batch_index in range(start_batch if epoch == start_epoch else 0, batch_count):
            indices = order[batch_index * args.batch_size : (batch_index + 1) * args.batch_size]
            accumulated = [torch.zeros_like(parameter, dtype=torch.float32, device=parameter.device) for parameter in parameters]
            for index in indices:
                optimizer.zero_grad(set_to_none=True)
                batch = collate_sft([dataset[index]], backend.tokenizer.pad_token_id)
                batch = {key: value.to(device) for key, value in batch.items()}
                loss = backend.model(**batch).loss
                loss.backward()
                norm_sq = torch.zeros((), device=device)
                for parameter in parameters:
                    if parameter.grad is not None:
                        norm_sq += parameter.grad.detach().float().pow(2).sum()
                clip = min(1.0, args.max_grad_norm / (float(torch.sqrt(norm_sq)) + 1e-12))
                for accumulator, parameter in zip(accumulated, parameters, strict=True):
                    if parameter.grad is not None:
                        accumulator.add_(parameter.grad.detach().float(), alpha=clip)
            optimizer.zero_grad(set_to_none=True)
            denominator = max(1, len(indices))
            for accumulator, parameter in zip(accumulated, parameters, strict=True):
                noise = torch.randn_like(accumulator) * (args.noise_multiplier * args.max_grad_norm)
                parameter.grad = ((accumulator + noise) / denominator).to(parameter.dtype)
            optimizer.step()
            global_step += 1
            if accountant is not None:
                accountant.step(noise_multiplier=args.noise_multiplier, sample_rate=sample_rate)
            if global_step % args.checkpoint_steps == 0:
                atomic_save(
                    {
                        "adapter": backend.adapter_state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "next_batch": batch_index + 1,
                        "global_step": global_step,
                        "accountant": accountant.state_dict() if accountant is not None else None,
                    },
                    checkpoint_path,
                )
        start_batch = 0
    backend.save_adapter(str(output))
    if accountant is not None:
        epsilon = accountant.get_epsilon(delta=args.delta)
        (output / "privacy.txt").write_text(f"epsilon={epsilon}\ndelta={args.delta}\n", encoding="utf-8")
    else:
        (output / "privacy.txt").write_text(
            "Install the privacy extra to compute epsilon with Opacus.\n",
            encoding="utf-8",
        )
    (output / "TRAINING_DONE").write_text("done\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
