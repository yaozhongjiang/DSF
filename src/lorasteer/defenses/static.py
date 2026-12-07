from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from lorasteer.oracle.base import ScoreOracle
from lorasteer.oracle.types import OracleResponse


@dataclass
class StaticDefenseConfig:
    kind: str = "none"
    top_k: int = 5
    decimals: int = 2
    noise_bound: float = 0.05
    temperature: float = 1.0
    top_p: float = 1.0
    rate_limit: int = 2000
    seed: int = 0


class StaticDefenseOracle(ScoreOracle):
    def __init__(self, underlying: ScoreOracle, config: StaticDefenseConfig):
        self.underlying = underlying
        self.config = config
        self.returned = 0

    @property
    def calls(self) -> int:
        return self.underlying.calls

    def _rng(self, prompt: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.config.seed}:{prompt}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        if self.config.kind == "rate_limit" and self.returned + len(prompts) > self.config.rate_limit:
            raise RuntimeError("Static rate limit reached")
        ordinary = self.underlying.query(prompts, logical_ids=logical_ids)
        outputs: list[OracleResponse] = []
        for response in ordinary:
            token_ids = response.token_ids.copy()
            scores = response.scores.copy().astype(np.float64)
            if self.config.kind == "top1":
                keep = np.argsort(scores)[::-1][:1]
            elif self.config.kind == "truncate":
                keep = np.argsort(scores)[::-1][: min(self.config.top_k, len(scores))]
            elif self.config.kind in {"top_p", "temp_top_p"}:
                adjusted = scores / max(self.config.temperature, 1e-6)
                order = np.argsort(adjusted)[::-1]
                probs = np.exp(adjusted[order] - np.max(adjusted[order]))
                probs = probs / probs.sum()
                cumulative = np.cumsum(probs)
                count = max(1, int(np.searchsorted(cumulative, self.config.top_p, side="left")) + 1)
                keep = order[:count]
            else:
                keep = np.arange(len(scores))
            token_ids, scores = token_ids[keep], scores[keep]
            if self.config.kind == "text_only":
                token_ids = np.asarray([int(response.winner_id)], dtype=np.int64)
                scores = np.zeros((1,), dtype=np.float64)
            elif self.config.kind == "ids_only":
                order = np.argsort(token_ids, kind="stable")
                token_ids = token_ids[order]
                scores = np.zeros_like(scores, dtype=np.float64)
            elif self.config.kind == "round":
                scores = np.round(scores, self.config.decimals)
            elif self.config.kind == "noise":
                scores += self._rng(response.prompt).uniform(-self.config.noise_bound, self.config.noise_bound, scores.shape)
            elif self.config.kind in {"temperature", "temp_top_p"}:
                scores /= max(self.config.temperature, 1e-6)
            if self.config.kind == "text_only":
                winner = int(token_ids[0])
            elif self.config.kind == "ids_only":
                winner = int(token_ids[0])
            else:
                winner = int(token_ids[int(np.argmax(scores))])
            outputs.append(
                OracleResponse(
                    prompt=response.prompt,
                    token_ids=token_ids.astype(np.int64),
                    scores=scores.astype(np.float32),
                    winner_id=winner,
                    generated_text=response.generated_text,
                    metadata={**response.metadata, "static_defense": self.config.kind},
                )
            )
        self.returned += len(outputs)
        return outputs
