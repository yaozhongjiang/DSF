from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import ScoreOracle
from .types import OracleResponse


class TokenMappingOracle(ScoreOracle):
    """Map victim token candidates into a proxy tokenizer by decode/re-encode.

    Only source tokens with a single-token image in the proxy vocabulary are retained,
    matching the cross-base protocol in the paper.
    """

    def __init__(self, underlying: ScoreOracle, source_tokenizer, target_tokenizer):
        self.underlying = underlying
        self.source = source_tokenizer
        self.target = target_tokenizer
        self.cache: dict[int, int | None] = {}

    @property
    def calls(self) -> int:
        return self.underlying.calls

    def _map(self, token_id: int) -> int | None:
        if token_id in self.cache:
            return self.cache[token_id]
        text = self.source.decode([int(token_id)])
        mapped = self.target.encode(text, add_special_tokens=False)
        value = int(mapped[0]) if len(mapped) == 1 else None
        self.cache[token_id] = value
        return value

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        responses = self.underlying.query(prompts, logical_ids=logical_ids)
        outputs: list[OracleResponse] = []
        for response in responses:
            token_ids: list[int] = []
            scores: list[float] = []
            for token_id, score in zip(response.token_ids, response.scores, strict=True):
                mapped = self._map(int(token_id))
                if mapped is not None:
                    token_ids.append(mapped)
                    scores.append(float(score))
            winner = self._map(int(response.winner_id))
            if not token_ids:
                raise RuntimeError("No victim candidates map to single proxy tokens")
            if winner is None:
                winner = token_ids[int(np.argmax(scores))]
            outputs.append(
                OracleResponse(
                    prompt=response.prompt,
                    token_ids=np.asarray(token_ids, dtype=np.int64),
                    scores=np.asarray(scores, dtype=np.float32),
                    winner_id=int(winner),
                    generated_text=response.generated_text,
                    metadata={**response.metadata, "token_mapped": True},
                )
            )
        return outputs
