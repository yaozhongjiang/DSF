from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from lorasteer.oracle.types import OracleResponse


def shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(tokens) < width:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[index : index + width]) for index in range(len(tokens) - width + 1)}


def jaccard(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / max(1, len(union))


@dataclass
class SessionEvent:
    timestamp: float
    prompt: str
    margin: float
    requested_scores: bool = True


@dataclass
class FeatureConfig:
    history_size: int = 128
    burst_window_seconds: float = 60.0
    burst_reference_calls: float = 20.0
    # Session score-API volume saturates by this many prior calls (Active/DSF is diverse).
    score_reference_calls: float = 32.0
    repeat_similarity: float = 0.92
    boundary_margin: float = 0.25


class SessionFeatureExtractor:
    def __init__(self, config: FeatureConfig):
        self.config = config
        self.history: deque[SessionEvent] = deque(maxlen=config.history_size)

    def extract(self, prompt: str, ordinary: OracleResponse, now: float | None = None) -> np.ndarray:
        now = time.time() if now is None else now
        current = shingles(prompt)
        similarities = [jaccard(current, shingles(event.prompt)) for event in self.history]
        template = max(similarities, default=0.0)
        pair = similarities[-1] if similarities else 0.0
        repeat = float(any(value >= self.config.repeat_similarity for value in similarities))
        # Saturating volume: diverse Active prompts lack template/repeat signal.
        score = min(1.0, (len(self.history) + 1) / max(self.config.score_reference_calls, 1.0))
        recent = [event for event in self.history if now - event.timestamp <= self.config.burst_window_seconds]
        burst = min(1.0, (len(recent) + 1) / max(self.config.burst_reference_calls, 1.0))
        if len(ordinary.scores) >= 2:
            ordered = np.sort(ordinary.scores)[::-1]
            margin = float(ordered[0] - ordered[1])
        else:
            margin = float("inf")
        boundary = 1.0 if margin <= self.config.boundary_margin else math.exp(
            -(margin - self.config.boundary_margin)
        )
        return np.asarray([template, pair, repeat, score, burst, boundary], dtype=np.float32)

    def update(self, prompt: str, ordinary: OracleResponse, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if len(ordinary.scores) >= 2:
            ordered = np.sort(ordinary.scores)[::-1]
            margin = float(ordered[0] - ordered[1])
        else:
            margin = float("inf")
        self.history.append(SessionEvent(now, prompt, margin))
