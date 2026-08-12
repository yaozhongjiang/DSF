from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OracleResponse:
    prompt: str
    token_ids: np.ndarray
    scores: np.ndarray
    winner_id: int
    generated_text: str | None = None
    full_logits: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "token_ids": self.token_ids.astype(np.int64),
            "scores": self.scores.astype(np.float32),
            "winner_id": int(self.winner_id),
            "generated_text": self.generated_text,
            "full_logits": None if self.full_logits is None else self.full_logits.astype(np.float32),
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "OracleResponse":
        return cls(
            prompt=payload["prompt"],
            token_ids=np.asarray(payload["token_ids"], dtype=np.int64),
            scores=np.asarray(payload["scores"], dtype=np.float32),
            winner_id=int(payload["winner_id"]),
            generated_text=payload.get("generated_text"),
            full_logits=None
            if payload.get("full_logits") is None
            else np.asarray(payload["full_logits"], dtype=np.float32),
            metadata=dict(payload.get("metadata", {})),
        )
