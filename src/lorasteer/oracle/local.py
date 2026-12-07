from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from lorasteer.models.interfaces import LanguageModelBackend

from .base import ScoreOracle
from .types import OracleResponse


class LocalModelOracle(ScoreOracle):
    def __init__(
        self,
        backend: LanguageModelBackend,
        top_k: int = 50,
        expose_full_logits: bool = False,
        score_type: str = "logprob",
        temperature: float = 1.0,
        query_batch_size: int = 32,
    ):
        self.query_batch_size = max(1, int(query_batch_size))
        self.backend = backend
        self.top_k = int(top_k)
        self.expose_full_logits = expose_full_logits
        self.score_type = score_type
        self.temperature = float(temperature)
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        del logical_ids
        # One forward over a whole fit cache (e.g. 2,000 Alpaca prompts) OOMs a 40 GB GPU.
        if len(prompts) > self.query_batch_size:
            out: list[OracleResponse] = []
            for start in range(0, len(prompts), self.query_batch_size):
                out.extend(self.query(prompts[start : start + self.query_batch_size]))
            return out
        batch = self.backend.encode(prompts)
        logits = self.backend.next_token_logits(batch, no_grad=True).float() / self.temperature
        if self.score_type == "logprob":
            scores_all = torch.log_softmax(logits, dim=-1)
        elif self.score_type == "logit":
            scores_all = logits
        else:
            raise ValueError(f"Unknown score type: {self.score_type}")
        k = scores_all.shape[-1] if self.top_k <= 0 else min(self.top_k, scores_all.shape[-1])
        values, ids = torch.topk(scores_all, k=k, dim=-1)
        responses: list[OracleResponse] = []
        for index, prompt in enumerate(prompts):
            winner = int(torch.argmax(logits[index]).item())
            responses.append(
                OracleResponse(
                    prompt=prompt,
                    token_ids=ids[index].detach().cpu().numpy(),
                    scores=values[index].detach().cpu().numpy(),
                    winner_id=winner,
                    generated_text=self.backend.tokenizer.decode([winner]),
                    full_logits=logits[index].detach().cpu().numpy() if self.expose_full_logits else None,
                    metadata={"score_type": self.score_type, "top_k": k},
                )
            )
        self._calls += len(prompts)
        return responses
