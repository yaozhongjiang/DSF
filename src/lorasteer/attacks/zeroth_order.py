from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.models.vectorizer import ParameterVectorizer
from lorasteer.oracle.base import ScoreOracle

from .common import collate_responses
from .losses import fvccd_loss


@dataclass
class ZerothOrderConfig:
    budget: int = 2000
    batch_size: int = 8
    directions: int = 25
    sigma: float = 0.01
    lr: float = 0.05
    seed: int = 77


class ZerothOrderAttack:
    def __init__(self, backend: LanguageModelBackend, oracle: ScoreOracle, config: ZerothOrderConfig):
        self.backend = backend
        self.oracle = oracle
        self.config = config
        self.vectorizer = ParameterVectorizer(backend.trainable_named_parameters())

    def run(
        self,
        prompts: Sequence[str],
        callback: Callable[[int], None] | None = None,
        *,
        start_round: int = 0,
    ) -> None:
        round_index = start_round
        cursor = start_round * self.config.batch_size
        while self.oracle.calls < self.config.budget and cursor < len(prompts):
            available = min(self.config.batch_size, self.config.budget - self.oracle.calls, len(prompts) - cursor)
            if available <= 0:
                break
            batch_prompts = list(prompts[cursor : cursor + available])
            responses = self.oracle.query(
                batch_prompts,
                logical_ids=[f"zo-{round_index:04d}-{i:03d}" for i in range(available)],
            )
            gradient = torch.zeros(self.vectorizer.total_numel, dtype=torch.float32)
            for direction_index in range(self.config.directions):
                direction = self.vectorizer.random_direction(
                    self.config.seed + round_index * 10_007 + direction_index,
                    device="cpu",
                )
                with self.vectorizer.perturb(direction, self.config.sigma):
                    logits_plus = self.backend.next_token_logits(self.backend.encode(batch_prompts), no_grad=True).float()
                    loss_plus = fvccd_loss(logits_plus, collate_responses(responses, logits_plus.device))
                with self.vectorizer.perturb(direction, -self.config.sigma):
                    logits_minus = self.backend.next_token_logits(self.backend.encode(batch_prompts), no_grad=True).float()
                    loss_minus = fvccd_loss(logits_minus, collate_responses(responses, logits_minus.device))
                score = float(loss_plus.detach().cpu() - loss_minus.detach().cpu())
                if not math.isfinite(score):
                    continue
                gradient.add_(direction, alpha=score)
            if not torch.isfinite(gradient).all():
                cursor += available
                round_index += 1
                if callback:
                    callback(round_index)
                continue
            gradient.div_(2 * self.config.directions * self.config.sigma)
            self.vectorizer.add_(gradient, alpha=-self.config.lr)
            cursor += available
            round_index += 1
            if callback:
                callback(round_index)
