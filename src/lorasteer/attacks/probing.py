from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.models.vectorizer import ParameterVectorizer
from lorasteer.oracle.base import ScoreOracle
from lorasteer.oracle.types import OracleResponse

from .common import collate_responses
from .losses import fvccd_loss


@dataclass
class ProbeConfig:
    budget: int = 400
    batch_size: int = 8
    directions_per_batch: int = 25
    sigma: float = 0.01
    eta: float = 1.0
    seed: int = 123
    distribution: str = "rademacher"
    objective: str = "fvccd"


@dataclass
class ProbeState:
    batch_index: int = 0
    accumulator: torch.Tensor | None = None
    score_sum: float = 0.0
    score_sq_sum: float = 0.0
    direction_count: int = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "accumulator": None if self.accumulator is None else self.accumulator.cpu(),
            "score_sum": self.score_sum,
            "score_sq_sum": self.score_sq_sum,
            "direction_count": self.direction_count,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ProbeState":
        return cls(
            batch_index=int(state.get("batch_index", 0)),
            accumulator=state.get("accumulator"),
            score_sum=float(state.get("score_sum", 0.0)),
            score_sq_sum=float(state.get("score_sq_sum", 0.0)),
            direction_count=int(state.get("direction_count", 0)),
        )

    @property
    def score_snr(self) -> float:
        if self.direction_count < 2:
            return 0.0
        mean = self.score_sum / self.direction_count
        variance = max(0.0, self.score_sq_sum / self.direction_count - mean * mean)
        return abs(mean) / math.sqrt(variance + 1e-12)


class CacheAwareAntitheticProber:
    def __init__(
        self,
        backend: LanguageModelBackend,
        oracle: ScoreOracle,
        config: ProbeConfig,
    ):
        self.backend = backend
        self.oracle = oracle
        self.config = config
        self.vectorizer = ParameterVectorizer(backend.trainable_named_parameters())

    def _distance(self, prompts: Sequence[str], responses: Sequence[OracleResponse]) -> float:
        encoded = self.backend.encode(prompts)
        logits = self.backend.next_token_logits(encoded, no_grad=True).float()
        teacher = collate_responses(responses, logits.device)
        if self.config.objective == "fvccd":
            return float(fvccd_loss(logits, teacher).detach().cpu())
        raise ValueError(f"Unknown probe objective: {self.config.objective}")

    def run(
        self,
        prompts: Sequence[str],
        *,
        state: ProbeState | None = None,
        checkpoint_callback: Callable[[ProbeState], None] | None = None,
    ) -> tuple[torch.Tensor, ProbeState]:
        state = state or ProbeState()
        if state.accumulator is None:
            state.accumulator = torch.zeros(self.vectorizer.total_numel, dtype=torch.float32)
        total_prompts = min(self.config.budget, len(prompts))
        batches = [
            list(prompts[start : start + self.config.batch_size])
            for start in range(0, total_prompts, self.config.batch_size)
        ]
        for batch_index in range(state.batch_index, len(batches)):
            batch_prompts = batches[batch_index]
            logical_ids = [f"probe-{batch_index:04d}-{i:03d}" for i in range(len(batch_prompts))]
            responses = self.oracle.query(batch_prompts, logical_ids=logical_ids)
            batch_accumulator = torch.zeros_like(state.accumulator)
            for direction_index in range(self.config.directions_per_batch):
                direction_seed = self.config.seed + batch_index * 100_003 + direction_index
                direction = self.vectorizer.random_direction(
                    direction_seed,
                    distribution=self.config.distribution,
                    normalize=True,
                    device="cpu",
                )
                with self.vectorizer.perturb(direction, alpha=self.config.sigma):
                    positive = self._distance(batch_prompts, responses)
                with self.vectorizer.perturb(direction, alpha=-self.config.sigma):
                    negative = self._distance(batch_prompts, responses)
                # inf-inf or nan distances must not poison the accumulator (else init NaNs all LoRA).
                if not (math.isfinite(positive) and math.isfinite(negative)):
                    continue
                score = positive - negative
                if not math.isfinite(score):
                    continue
                batch_accumulator.add_(direction, alpha=score)
                state.score_sum += score
                state.score_sq_sum += score * score
                state.direction_count += 1
            batch_accumulator.div_(2 * self.config.directions_per_batch * self.config.sigma)
            if torch.isfinite(batch_accumulator).all():
                state.accumulator.add_(batch_accumulator)
            state.batch_index = batch_index + 1
            if checkpoint_callback:
                checkpoint_callback(state)
        direction = -state.accumulator
        if not torch.isfinite(direction).all() or float(direction.norm()) < 1e-12:
            direction = torch.zeros_like(direction)
        else:
            direction = direction / direction.norm().clamp_min(1e-12)
        return direction, state

    def apply_initialization(self, direction: torch.Tensor) -> None:
        if direction.numel() == 0 or not torch.isfinite(direction).all():
            return
        self.vectorizer.add_(direction, alpha=self.config.eta)
