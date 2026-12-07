from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch


@dataclass
class ModelBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompts: list[str]


@dataclass
class ScoreBatch:
    logits: torch.Tensor
    token_ids: torch.Tensor | None = None
    metadata: dict[str, Any] | None = None


class LanguageModelBackend(ABC):
    tokenizer: Any
    vocab_size: int
    device: torch.device

    @abstractmethod
    def encode(self, prompts: Sequence[str]) -> ModelBatch:
        raise NotImplementedError

    @abstractmethod
    def next_token_logits(self, batch: ModelBatch, *, no_grad: bool = True) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        raise NotImplementedError

    @abstractmethod
    def trainable_named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        raise NotImplementedError

    @abstractmethod
    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        raise NotImplementedError

    @abstractmethod
    @contextmanager
    def adapter_disabled(self) -> Iterator[None]:
        raise NotImplementedError

    @abstractmethod
    def save_adapter(self, path: str) -> None:
        raise NotImplementedError

    def eval(self) -> None:
        """Switch underlying modules to eval mode when applicable."""

    def train(self, mode: bool = True) -> None:
        """Switch underlying modules to train/eval mode when applicable."""
        del mode

    def full_state_payload(self) -> dict[str, Any]:
        return {"adapter": {k: v.detach().cpu() for k, v in self.adapter_state_dict().items()}}

    def load_full_state_payload(self, payload: dict[str, Any]) -> None:
        self.load_adapter_state_dict(payload["adapter"])
