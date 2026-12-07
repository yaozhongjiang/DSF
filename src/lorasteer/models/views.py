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


class DualFuseView(LanguageModelBackend):
    """Read-only DSF proxy: next-token log-probs of the fused specialist mixture."""

    def __init__(self, backend: LanguageModelBackend, artifact: dict, *, top_k: int = 10):
        self.backend = backend
        self.artifact = artifact
        self.top_k = top_k
        self.tokenizer = backend.tokenizer
        self.vocab_size = backend.vocab_size
        self.device = backend.device

    def encode(self, prompts: Sequence[str]) -> ModelBatch:
        return self.backend.encode(prompts)

    def next_token_logits(self, batch: ModelBatch, *, no_grad: bool = True) -> torch.Tensor:
        from lorasteer.evaluation.metrics import dual_fuse_probs

        del no_grad
        probs, _ = dual_fuse_probs(self.backend, batch.prompts, self.artifact, top_k=self.top_k)
        return probs.clamp_min(1e-12).log()

    def generate_text(self, prompts: Sequence[str], **kwargs) -> list[str]:
        raise NotImplementedError("DualFuseView scores next-token labels only")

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
        with self.backend.adapter_disabled():
            yield

    def save_adapter(self, path: str) -> None:
        raise RuntimeError("DualFuseView has no single adapter")
