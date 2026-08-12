from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .base import ScoreOracle
from .types import OracleResponse


class AveragingOracle(ScoreOracle):
    """Repeat each logical prompt and average exposed scores on the token union."""

    def __init__(self, underlying: ScoreOracle, repeats: int):
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        self.underlying = underlying
        self.repeats = repeats

    @property
    def calls(self) -> int:
        return self.underlying.calls

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        if logical_ids is None:
            logical_ids = [f"avg-{self.calls + index:08d}" for index in range(len(prompts))]
        outputs: list[OracleResponse] = []
        for prompt, logical_id in zip(prompts, logical_ids, strict=True):
            repeated = self.underlying.query(
                [prompt] * self.repeats,
                logical_ids=[f"{logical_id}-r{index:03d}" for index in range(self.repeats)],
            )
            values: dict[int, list[float]] = defaultdict(list)
            for response in repeated:
                for token_id, score in zip(response.token_ids, response.scores, strict=True):
                    values[int(token_id)].append(float(score))
            token_ids = np.asarray(list(values), dtype=np.int64)
            scores = np.asarray(
                [sum(values[int(token_id)]) / len(values[int(token_id)]) for token_id in token_ids],
                dtype=np.float32,
            )
            order = np.argsort(scores)[::-1]
            token_ids, scores = token_ids[order], scores[order]
            outputs.append(
                OracleResponse(
                    prompt=prompt,
                    token_ids=token_ids,
                    scores=scores,
                    winner_id=int(token_ids[0]),
                    generated_text=repeated[0].generated_text,
                    metadata={
                        "averaging_repeats": self.repeats,
                        "escalation_fraction": sum(
                            int(item.metadata.get("bead_state", 0) == 2) for item in repeated
                        )
                        / self.repeats,
                    },
                )
            )
        return outputs
