from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import torch

from .interfaces import LanguageModelBackend, ModelBatch


class AdapterDisabledView(LanguageModelBackend):
    def __init__(self, backend: LanguageModelBackend):
        self.backend = backend
        self.tokenizer = backend.tokenizer
        self.vocab_size = backend.vocab_size
        self.device = backend.device

    def encode(self, prompts: Sequence[str]) -> ModelBatch:
        return self.backend.encode(prompts)

    def next_token_logits(self, batch: ModelBatch, *, no_grad: bool = True) -> torch.Tensor:
        with self.backend.adapter_disabled():
            return self.backend.next_token_logits(batch, no_grad=no_grad)

    def generate_text(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> list[str]:
        if not hasattr(self.backend, "generate_text"):
            raise RuntimeError("Underlying backend does not support generate_text")
        with self.backend.adapter_disabled():
            return self.backend.generate_text(
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return []

    def trainable_named_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        return []

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {}

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        del state

    @contextmanager
    def adapter_disabled(self) -> Iterator[None]:
        yield

    def save_adapter(self, path: str) -> None:
        raise RuntimeError("AdapterDisabledView has no adapter")
