from __future__ import annotations

import random
import time
from typing import Sequence

from .base import ScoreOracle
from .types import OracleResponse


class NetworkEmulatorOracle(ScoreOracle):
    def __init__(
        self,
        underlying: ScoreOracle,
        latency_ms: float = 0.0,
        jitter_ms: float = 0.0,
        timeout_probability: float = 0.0,
        retries: int = 0,
        seed: int = 0,
    ):
        self.underlying = underlying
        self.latency_ms = latency_ms
        self.jitter_ms = jitter_ms
        self.timeout_probability = timeout_probability
        self.retries = retries
        self.rng = random.Random(seed)

    @property
    def calls(self) -> int:
        return self.underlying.calls

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        attempt = 0
        while True:
            delay = max(0.0, self.latency_ms + self.rng.gauss(0, self.jitter_ms)) / 1000.0
            if delay:
                time.sleep(delay)
            if self.rng.random() < self.timeout_probability:
                if attempt >= self.retries:
                    raise TimeoutError("Injected retryable timeout")
                attempt += 1
                continue
            return self.underlying.query(prompts, logical_ids=logical_ids)
