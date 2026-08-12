from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from lorasteer.oracle.types import OracleResponse


@dataclass
class TeacherBatch:
    token_ids: torch.Tensor
    scores: torch.Tensor
    mask: torch.Tensor
    winner_ids: torch.Tensor


def collate_responses(
    responses: Sequence[OracleResponse],
    device: str | torch.device,
    pad_token_id: int = 0,
) -> TeacherBatch:
    width = max(len(response.token_ids) for response in responses)
    token_ids = torch.full((len(responses), width), pad_token_id, dtype=torch.long, device=device)
    scores = torch.full((len(responses), width), -1e9, dtype=torch.float32, device=device)
    mask = torch.zeros((len(responses), width), dtype=torch.bool, device=device)
    winner_ids = torch.empty(len(responses), dtype=torch.long, device=device)
    for row, response in enumerate(responses):
        length = len(response.token_ids)
        token_ids[row, :length] = torch.as_tensor(response.token_ids, dtype=torch.long, device=device)
        scores[row, :length] = torch.as_tensor(response.scores, dtype=torch.float32, device=device)
        mask[row, :length] = True
        winner_ids[row] = int(response.winner_id)
    return TeacherBatch(token_ids=token_ids, scores=scores, mask=mask, winner_ids=winner_ids)


def iter_minibatches(items: Sequence[int], batch_size: int) -> Iterable[list[int]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def stable_softmax(scores: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    masked = scores / temperature
    masked = masked.masked_fill(~mask, -torch.inf)
    probs = torch.softmax(masked, dim=-1)
    return torch.nan_to_num(probs, nan=0.0)


def response_margin(response: OracleResponse, clip_min: float = 0.0, clip_max: float = 0.5) -> float:
    if len(response.scores) < 2:
        return clip_min
    ordered = np.sort(response.scores)[::-1]
    return float(np.clip(ordered[0] - ordered[1], clip_min, clip_max))
