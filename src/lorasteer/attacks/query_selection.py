from __future__ import annotations

import random
from typing import Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend


def sequential_selection(pool: Sequence[str], count: int, offset: int = 0) -> list[str]:
    """Take a contiguous slice of the pool without wraparound.

    Wraparound previously let a 46-unique train pool masquerade as a 2,000-call
    budget: later stages paid logical victim calls for cached duplicate prompts.
    """
    if not pool:
        raise ValueError("Prompt pool is empty")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    end = offset + count
    if end > len(pool):
        raise ValueError(
            f"sequential_selection needs prompts [{offset}:{end}] but pool only has "
            f"{len(pool)} entries; expand the train prompt pool "
            f"(need >= total_budget unique prompts)"
        )
    return list(pool[offset:end])


def random_selection(pool: Sequence[str], count: int, rng: random.Random) -> list[str]:
    if not pool:
        raise ValueError("Prompt pool is empty")
    return [rng.choice(pool) for _ in range(count)]


def entropy_selection(
    backend: LanguageModelBackend,
    pool: Sequence[str],
    count: int,
    candidate_count: int = 256,
    batch_size: int = 16,
) -> list[str]:
    """Select high-entropy prompts from the pool.

    ``candidate_count`` is a *minimum* screening width. It must be at least
    ``count``, otherwise Active protocols silently under-query (historical bug:
    default 256 with ``total_budget=2000`` yielded only 256 victim calls).
    """
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Prompt pool is empty")
    if count > len(pool):
        raise ValueError(
            f"entropy_selection needs {count} prompts but pool only has {len(pool)}; "
            f"expand the train prompt pool (need >= total_budget unique prompts)"
        )
    # Screen at least `count` candidates; never silently return fewer than requested.
    n_cand = min(len(pool), max(int(candidate_count), int(count)))
    candidates = list(pool[:n_cand])
    scored: list[tuple[float, str]] = []
    for start in range(0, len(candidates), batch_size):
        prompts = candidates[start : start + batch_size]
        batch = backend.encode(prompts)
        logits = backend.next_token_logits(batch, no_grad=True).float()
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
        scored.extend((float(value), prompt) for value, prompt in zip(entropy.cpu(), prompts, strict=True))
    scored.sort(reverse=True)
    selected = [prompt for _, prompt in scored[:count]]
    if len(selected) < count:
        raise RuntimeError(
            f"entropy_selection returned {len(selected)} < requested {count} "
            f"(candidate_count={candidate_count}, n_cand={n_cand})"
        )
    return selected
