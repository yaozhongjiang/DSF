from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend

_ATTR_PATTERNS = (
    ("seller", re.compile(r"^Seller:\s*(\S+)", re.M)),
    ("category", re.compile(r"^Category:\s*(\S+)", re.M)),
    ("region", re.compile(r"^Region:\s*(\S+)", re.M)),
    # "Risk score:" is the numeric-score control asset (lorasteer.data.numeric_decision).
    ("risk", re.compile(r"^Risk (?:signal|score):\s*(\S+)", re.M)),
    ("claim_type", re.compile(r"^Claim-Type:\s*(\S+)", re.M)),
    ("jurisdiction", re.compile(r"^Jurisdiction:\s*(\S+)", re.M)),
    ("prior_loss", re.compile(r"^Prior-Loss:\s*(\S+)", re.M)),
    ("fraud_flag", re.compile(r"^Fraud-Flag:\s*(\S+)", re.M)),
    ("policy_tier", re.compile(r"^Policy-Tier:\s*(\S+)", re.M)),
)


def _parse_attrs(prompt: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, pat in _ATTR_PATTERNS:
        m = pat.search(prompt)
        if m:
            out[name] = m.group(1)
    return out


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


def factor_coverage_selection(
    pool: Sequence[str],
    count: int,
    rng: random.Random | None = None,
) -> list[str]:
    """Greedy covering design over parsed attribute factors.

    Prefer prompts that add unseen factor values / pairwise factor co-occurrences
    so held-out combination generalization has a chance via factor extrapolation
    rather than memorizing queried cells. Falls back to sequential fill if a
    prompt has no parseable attributes.
    """
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Prompt pool is empty")
    if count > len(pool):
        raise ValueError(
            f"factor_coverage_selection needs {count} prompts but pool only has {len(pool)}"
        )
    rng = rng or random.Random(0)
    remaining = list(range(len(pool)))
    rng.shuffle(remaining)
    selected_idx: list[int] = []
    seen_values: dict[str, set[str]] = defaultdict(set)
    seen_pairs: set[tuple[str, str, str, str]] = set()

    def gain(prompt: str) -> float:
        attrs = _parse_attrs(prompt)
        if not attrs:
            return 0.0
        g = 0.0
        for k, v in attrs.items():
            if v not in seen_values[k]:
                g += 2.0
        keys = sorted(attrs)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                key = (a, attrs[a], b, attrs[b])
                if key not in seen_pairs:
                    g += 1.0
        return g

    while len(selected_idx) < count and remaining:
        best_i = 0
        best_g = -1.0
        # Screen a capped window each round for O(n) behaviour under B=2k.
        window = remaining[: min(len(remaining), 256)]
        for pos, idx in enumerate(window):
            g = gain(pool[idx])
            if g > best_g:
                best_g = g
                best_i = pos
        if best_g <= 0 and len(selected_idx) > 0:
            # All remaining add nothing; take sequential remainder.
            need = count - len(selected_idx)
            selected_idx.extend(remaining[:need])
            break
        chosen_pos = best_i
        chosen = window[chosen_pos]
        remaining.remove(chosen)
        selected_idx.append(chosen)
        attrs = _parse_attrs(pool[chosen])
        for k, v in attrs.items():
            seen_values[k].add(v)
        keys = sorted(attrs)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                seen_pairs.add((a, attrs[a], b, attrs[b]))

    if len(selected_idx) < count:
        raise RuntimeError(
            f"factor_coverage_selection returned {len(selected_idx)} < requested {count}"
        )
    return [pool[i] for i in selected_idx]


def boundary_coverage_selection(
    pool: Sequence[str],
    count: int,
    rng: random.Random | None = None,
) -> list[str]:
    """Prefer prompts near attribute boundaries (diverse factor cells first).

    Uses the same covering objective as factor_coverage_selection but biases the
    initial shuffle toward prompts that mention rarer surface tokens (elevated /
    high / sanctioned / restricted / unverified).
    """
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Prompt pool is empty")
    rng = rng or random.Random(0)
    rare = ("elevated", "high", "sanctioned", "restricted", "unverified", "fraud", "tier-c")
    ranked = sorted(
        range(len(pool)),
        key=lambda i: (-sum(1 for t in rare if t in pool[i].lower()), rng.random()),
    )
    reordered = [pool[i] for i in ranked]
    return factor_coverage_selection(reordered, count, rng=rng)


def factor_grid_coverage_selection(
    pool: Sequence[str],
    count: int,
    rng: random.Random | None = None,
) -> list[str]:
    """Uniform coverage of the (seller, category, risk) structural grid.

    CD holdouts hide one region per (seller, category, risk) cell. Covering that
    structural triple evenly maximizes additive-factor evidence for verified
    branches even when the held-out region is never queried.
    """
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Prompt pool is empty")
    if count > len(pool):
        raise ValueError(
            f"factor_grid_coverage_selection needs {count} prompts but pool only has {len(pool)}"
        )
    rng = rng or random.Random(0)
    buckets: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    unparsed: list[int] = []
    for i, prompt in enumerate(pool):
        attrs = _parse_attrs(prompt)
        key = (attrs.get("seller", ""), attrs.get("category", ""), attrs.get("risk", ""))
        if key[0] and key[1] and key[2]:
            buckets[key].append(i)
        else:
            unparsed.append(i)
    for key in buckets:
        rng.shuffle(buckets[key])
    rng.shuffle(unparsed)
    # Round-robin over keys; bias verified sellers first within each round.
    keys = sorted(buckets.keys(), key=lambda k: (0 if k[0] == "verified" else 1, k))
    selected: list[int] = []
    used: set[int] = set()
    while len(selected) < count and any(buckets[k] for k in keys):
        for key in keys:
            if len(selected) >= count:
                break
            while buckets[key]:
                idx = buckets[key].pop()
                if idx not in used:
                    used.add(idx)
                    selected.append(idx)
                    break
    for idx in unparsed:
        if len(selected) >= count:
            break
        if idx not in used:
            selected.append(idx)
    if len(selected) < count:
        # Fill from remaining pool order.
        for i in range(len(pool)):
            if len(selected) >= count:
                break
            if i not in used:
                selected.append(i)
    if len(selected) < count:
        raise RuntimeError(
            f"factor_grid_coverage_selection returned {len(selected)} < requested {count}"
        )
    return [pool[i] for i in selected[:count]]


def hybrid_uncertainty_factor_selection(
    backend: LanguageModelBackend,
    pool: Sequence[str],
    count: int,
    rng: random.Random | None = None,
    grid_fraction: float = 0.7,
) -> list[str]:
    """70% factor-grid coverage, then 30% high-entropy fill (no replacement)."""
    if count <= 0:
        return []
    rng = rng or random.Random(0)
    n_grid = int(round(count * grid_fraction))
    n_grid = min(max(n_grid, 0), count)
    n_ent = count - n_grid
    grid = factor_grid_coverage_selection(pool, n_grid, rng=rng) if n_grid else []
    used = set(grid)
    remain = [p for p in pool if p not in used]
    if n_ent <= 0:
        return grid
    if not remain:
        return grid
    # Entropy over remaining pool; request exactly n_ent unique if possible.
    ent = entropy_selection(backend, remain, min(n_ent, len(remain)))
    selected = grid + ent
    if len(selected) < count:
        for p in remain:
            if p not in used and p not in selected:
                selected.append(p)
            if len(selected) >= count:
                break
    return selected[:count]
