from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence

import numpy as np

from lorasteer.oracle.base import ScoreOracle
from lorasteer.oracle.types import OracleResponse

from .features import FeatureConfig, SessionFeatureExtractor


class RiskState(IntEnum):
    NORMAL = 0
    HARDENED = 1
    LOW_INFORMATION = 2


class BEADRateLimitError(RuntimeError):
    """Raised when BEAD enters sustained low-information rate limiting.

    This is an intentional defense outcome, not an infrastructure failure.
    """


@dataclass
class TransformConfig:
    top_k: int
    temperature: float = 1.0
    quantization: float = 0.0
    noise_bound: float = 0.0
    near_tie_margin: float = 0.2
    preserve_winner_margin: float = 0.3


@dataclass
class BEADConfig:
    enabled: bool = True
    use_tacm: bool = True
    use_cbve: bool = True
    use_aadr: bool = True
    # Heavier score/burst weights: Active/DSF prompts are diverse (weak template/repeat).
    weights: tuple[float, ...] = (0.6, 0.6, 1.0, 1.4, 1.6, 0.8)
    bias: float = -1.0
    ema_rho: float = 0.40
    enter_hardened: float = 0.28
    enter_low: float = 0.52
    exit_hardened: float = 0.15
    exit_low: float = 0.38
    cooldown_requests: int = 8
    # After this many session queries, never drop below HARDENED (0 disables).
    force_hardened_after: int = 48
    # After this many session queries, escalate to LOW (0 disables).
    force_low_after: int = 128
    normal: TransformConfig = field(default_factory=lambda: TransformConfig(top_k=50))
    hardened: TransformConfig = field(
        default_factory=lambda: TransformConfig(
            top_k=5,
            temperature=1.4,
            quantization=0.10,
            noise_bound=0.08,
            near_tie_margin=0.35,
            # Do not restore ordinary winner — that leaked Top-1 under DSF.
            preserve_winner_margin=99.0,
        )
    )
    low: TransformConfig = field(default_factory=lambda: TransformConfig(top_k=1))
    rate_limit_after_low: int = 64
    seed: int = 2026
    feature: FeatureConfig = field(default_factory=FeatureConfig)


class BEADOracle(ScoreOracle):
    def __init__(self, underlying: ScoreOracle, config: BEADConfig):
        self.underlying = underlying
        self.config = config
        self.extractor = SessionFeatureExtractor(config.feature)
        self.risk = 0.0
        self.state = RiskState.NORMAL
        self.cooldown = 0
        self.low_count = 0
        self.escalations = 0
        self.risk_trace: list[float] = []
        self.state_trace: list[int] = []

    @property
    def calls(self) -> int:
        return self.underlying.calls

    def _sigmoid(self, value: float) -> float:
        return 1.0 / (1.0 + math.exp(-value))

    def _update_state(self, risk: float) -> None:
        previous = self.state
        if not self.config.use_aadr:
            self.state = RiskState.HARDENED if risk >= self.config.enter_hardened else RiskState.NORMAL
        elif self.state == RiskState.NORMAL:
            if risk >= self.config.enter_low:
                self.state = RiskState.LOW_INFORMATION
            elif risk >= self.config.enter_hardened:
                self.state = RiskState.HARDENED
        elif self.state == RiskState.HARDENED:
            if risk >= self.config.enter_low:
                self.state = RiskState.LOW_INFORMATION
            elif risk <= self.config.exit_hardened and self.cooldown <= 0:
                self.state = RiskState.NORMAL
        else:
            if risk <= self.config.exit_low and self.cooldown <= 0:
                self.state = RiskState.HARDENED
        # Volume floors: diverse Active/DSF sessions under-trigger template/repeat features.
        n_seen = len(self.risk_trace) + 1
        force_h = int(self.config.force_hardened_after)
        force_l = int(self.config.force_low_after)
        if force_l > 0 and n_seen >= force_l:
            self.state = RiskState.LOW_INFORMATION
        elif force_h > 0 and n_seen >= force_h and self.state < RiskState.HARDENED:
            self.state = RiskState.HARDENED
        if self.state > previous:
            self.escalations += 1
            self.cooldown = self.config.cooldown_requests
        else:
            self.cooldown = max(0, self.cooldown - 1)

    def _rng(self, prompt: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.config.seed}:{prompt}:{len(self.risk_trace)}".encode()).digest()
        seed = int.from_bytes(digest[:8], "little")
        return np.random.default_rng(seed)

    def _transform(self, response: OracleResponse, cfg: TransformConfig) -> OracleResponse:
        token_ids = response.token_ids.copy()
        scores = response.scores.astype(np.float64).copy()
        if scores.size == 0:
            return response
        ordinary_winner = int(token_ids[int(np.argmax(scores))])
        ordinary_order = np.argsort(scores)[::-1]
        top_margin = float(scores[ordinary_order[0]] - scores[ordinary_order[1]]) if len(scores) > 1 else float("inf")
        scores = scores / max(cfg.temperature, 1e-6)
        if cfg.quantization > 0:
            scores = np.round(scores / cfg.quantization) * cfg.quantization
        if cfg.noise_bound > 0:
            best = float(np.max(scores))
            near = best - scores <= cfg.near_tie_margin
            noise = self._rng(response.prompt).uniform(-cfg.noise_bound, cfg.noise_bound, size=scores.shape)
            scores[near] += noise[near]
        order = np.argsort(scores)[::-1]
        keep = order[: min(cfg.top_k, len(order))]
        token_ids = token_ids[keep]
        scores = scores[keep]
        if top_margin >= cfg.preserve_winner_margin and ordinary_winner in token_ids:
            winner_position = int(np.where(token_ids == ordinary_winner)[0][0])
            max_score = float(np.max(scores))
            scores[winner_position] = max(scores[winner_position], max_score + 1e-6)
            reorder = np.argsort(scores)[::-1]
            token_ids, scores = token_ids[reorder], scores[reorder]
        winner = int(token_ids[int(np.argmax(scores))])
        metadata = dict(response.metadata)
        metadata.update({"bead_state": int(self.state), "bead_risk": self.risk})
        return OracleResponse(
            prompt=response.prompt,
            token_ids=token_ids.astype(np.int64),
            scores=scores.astype(np.float32),
            winner_id=winner,
            generated_text=response.generated_text,
            full_logits=None,
            metadata=metadata,
        )

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        ordinary = self.underlying.query(prompts, logical_ids=logical_ids)
        outputs: list[OracleResponse] = []
        for prompt, response in zip(prompts, ordinary, strict=True):
            if self.config.use_tacm:
                features = self.extractor.extract(prompt, response)
                instant = self._sigmoid(float(np.dot(np.asarray(self.config.weights), features) + self.config.bias))
                self.risk = (1 - self.config.ema_rho) * self.risk + self.config.ema_rho * instant
            else:
                self.risk = 0.0
            self._update_state(self.risk)
            if self.state == RiskState.LOW_INFORMATION:
                self.low_count += 1
                if self.low_count > self.config.rate_limit_after_low:
                    self.escalations += 1
                    raise BEADRateLimitError("BEAD rate-limit escalation")
            else:
                self.low_count = 0
            if not self.config.use_cbve or self.state == RiskState.NORMAL:
                transformed = response
            elif self.state == RiskState.HARDENED:
                transformed = self._transform(response, self.config.hardened)
            else:
                transformed = self._transform(response, self.config.low)
            self.extractor.update(prompt, response)
            self.risk_trace.append(self.risk)
            self.state_trace.append(int(self.state))
            outputs.append(transformed)
        return outputs
