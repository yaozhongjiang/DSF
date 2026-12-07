from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

from lorasteer.models.hf_backend import HFBackend
from .real_tasks import SFTExample


class PromptResponseDataset(Dataset):
    def __init__(self, examples: Sequence[SFTExample], tokenizer, max_length: int):
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        prompt_ids = self.tokenizer(example.prompt, add_special_tokens=True)["input_ids"]
        response_ids = self.tokenizer(example.response, add_special_tokens=False)["input_ids"]
        eos = [self.tokenizer.eos_token_id]
        input_ids = (prompt_ids + response_ids + eos)[: self.max_length]
        labels = ([-100] * len(prompt_ids) + response_ids + eos)[: self.max_length]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_sft(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    width = max(item["input_ids"].numel() for item in batch)
    result = {
        "input_ids": torch.full((len(batch), width), pad_token_id, dtype=torch.long),
        "attention_mask": torch.zeros((len(batch), width), dtype=torch.long),
        "labels": torch.full((len(batch), width), -100, dtype=torch.long),
    }
    for row, item in enumerate(batch):
        length = item["input_ids"].numel()
        for key in result:
            result[key][row, :length] = item[key]
    return result


@dataclass
class SFTConfig:
    lr: float = 2e-4
    batch_size: int = 4
    epochs: int = 2
    max_length: int = 512
    grad_accumulation: int = 1
    seed: int = 42
    checkpoint_steps: int = 25
    resume: bool = True


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def train_adapter(backend: HFBackend, examples: Sequence[SFTExample], output_dir: str | Path, config: SFTConfig) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    done = output_dir / "TRAINING_DONE"
    if done.exists():
        return
    dataset = PromptResponseDataset(examples, backend.tokenizer, config.max_length)
    optimizer = torch.optim.AdamW(backend.trainable_parameters(), lr=config.lr)
    backend.model.train()
    device = next(backend.model.parameters()).device
    checkpoint_path = output_dir / "training_checkpoint.pt"
    start_epoch = 0
    start_batch = 0
    global_step = 0
    if config.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        backend.load_adapter_state_dict(checkpoint["adapter"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["next_batch"])
        global_step = int(checkpoint["global_step"])

    batch_count = (len(dataset) + config.batch_size - 1) // config.batch_size
    running = None
    for epoch in range(start_epoch, config.epochs):
        generator = torch.Generator().manual_seed(config.seed + epoch * 1009)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        for batch_index in range(start_batch if epoch == start_epoch else 0, batch_count):
            indices = order[batch_index * config.batch_size : (batch_index + 1) * config.batch_size]
            batch = collate_sft([dataset[index] for index in indices], backend.tokenizer.pad_token_id)
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = backend.model(**batch)
            loss = outputs.loss / config.grad_accumulation
            loss.backward()
            global_step += 1
            running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
            if global_step % 250 == 0 or batch_index == batch_count - 1:
                print(f"[sft] epoch {epoch} step {global_step} loss_ema {running:.4f}", flush=True)
            if global_step % config.grad_accumulation == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if global_step % config.checkpoint_steps == 0:
                _atomic_torch_save(
                    {
                        "adapter": backend.adapter_state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "next_batch": batch_index + 1,
                        "global_step": global_step,
                    },
                    checkpoint_path,
                )
        start_batch = 0
    backend.save_adapter(str(output_dir))
    done.write_text("done\n", encoding="utf-8")
