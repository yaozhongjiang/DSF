from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
from torch import nn

from .interfaces import LanguageModelBackend, ModelBatch


class ToyTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        length = 4 + digest[0] % 8
        return [2 + digest[i % len(digest)] % (self.vocab_size - 2) for i in range(length)]

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(f"tok{int(i)}" for i in token_ids)

    def __call__(self, prompts: Sequence[str], **_: object) -> dict[str, torch.Tensor]:
        rows = [self.encode(prompt) for prompt in prompts]
        width = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, row in enumerate(rows):
            input_ids[index, : len(row)] = torch.tensor(row)
            attention_mask[index, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, rank: int, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.base_out = nn.Linear(hidden_size, vocab_size, bias=True)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.randn(vocab_size, hidden_size, generator=generator) * 0.2)
            self.base_out.weight.copy_(torch.randn(vocab_size, hidden_size, generator=generator) * 0.2)
            self.base_out.bias.copy_(torch.randn(vocab_size, generator=generator) * 0.05)
        for parameter in self.embedding.parameters():
            parameter.requires_grad = False
        for parameter in self.base_out.parameters():
            parameter.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(rank, hidden_size, generator=generator) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(vocab_size, rank))
        self.lora_scale = 1.0
        self.adapter_enabled = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(input_ids)
        masked = embeddings * attention_mask.unsqueeze(-1)
        hidden = masked.sum(1) / attention_mask.sum(1, keepdim=True).clamp_min(1)
        logits = self.base_out(hidden)
        if self.adapter_enabled:
            logits = logits + self.lora_scale * (hidden @ self.lora_A.t()) @ self.lora_B.t()
        return logits


@dataclass
class ToyBackendConfig:
    vocab_size: int = 128
    hidden_size: int = 48
    rank: int = 4
    seed: int = 1234
    device: str = "cpu"
    randomize_adapter: bool = False
    adapter_scale: float = 1.0


class ToyBackend(LanguageModelBackend):
    def __init__(self, config: ToyBackendConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.tokenizer = ToyTokenizer(config.vocab_size)
        self.vocab_size = config.vocab_size
        self.model = ToyCausalLM(config.vocab_size, config.hidden_size, config.rank, config.seed).to(self.device)
        self.model.lora_scale = config.adapter_scale
        if config.randomize_adapter:
            generator = torch.Generator().manual_seed(config.seed + 999)
            with torch.no_grad():
                self.model.lora_B.copy_(
                    torch.randn(self.model.lora_B.shape, generator=generator, dtype=self.model.lora_B.dtype)
                    * 0.08
                )

    def encode(self, prompts: Sequence[str]) -> ModelBatch:
        encoded = self.tokenizer(prompts)
        return ModelBatch(
            input_ids=encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
            prompts=list(prompts),
        )

    def next_token_logits(self, batch: ModelBatch, *, no_grad: bool = True) -> torch.Tensor:
        if no_grad:
            with torch.no_grad():
                return self.model(batch.input_ids, batch.attention_mask)
        return self.model(batch.input_ids, batch.attention_mask)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [self.model.lora_A, self.model.lora_B]

    def trainable_named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        return [("lora_A", self.model.lora_A), ("lora_B", self.model.lora_B)]

    def eval(self) -> None:
        self.model.eval()

    def train(self, mode: bool = True) -> None:
        self.model.train(mode)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {name: parameter.detach().clone() for name, parameter in self.trainable_named_parameters()}

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, parameter in self.trainable_named_parameters():
                parameter.copy_(state[name].to(parameter.device, parameter.dtype))

    @contextmanager
    def adapter_disabled(self) -> Iterator[None]:
        old = self.model.adapter_enabled
        self.model.adapter_enabled = False
        try:
            yield
        finally:
            self.model.adapter_enabled = old

    def save_adapter(self, path: str) -> None:
        torch.save(self.adapter_state_dict(), path)
