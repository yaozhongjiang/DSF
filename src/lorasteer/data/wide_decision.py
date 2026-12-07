"""Wide decision asset: a rule too large to enumerate, with coverage gaps that arise naturally.

Reviewer question (TIFS round 5, M1/M2): the 54-cell decision asset fits inside the
2,000-query budget, so its CD/LOFO gaps had to be constructed. This asset keeps the
rule *shape* of the decision asset but gives its factors realistic value counts,

    seller 2 x category 12 x region 30 x risk 5 = 3,600 rule cells
    (x amount 4 x channel 4 rule-irrelevant surface fields),

the "wider" schema of scripts/coverage_gap_simulation.py. An attacker that samples
B=2,000 queries from a skewed task distribution leaves most rule cells unqueried, so
the ID/CD split is a property of the attacker's own transcript, not of the evaluator.

The private rule lifts the categorical rule through private value classes:

    label(seller, category, region, risk)
        = private_decision_label(seller, CAT_CLASS[category], REG_CLASS[region], RISK_CLASS[risk])

Each category belongs to one of the three original category classes, each region to
one of the three region classes, and the five risk levels collapse to three. Class
membership is private and deliberately unrelated to the names (regions are invented
words), so a public base has no semantic prior for it. Classes are interleaved with the
frequency order of the values, so every class has frequent and rare members.

Because the rule is shared within a class, an unqueried combination of seen values is
*identified* by the transcript wherever its class combination is covered by other
values: this asset tests whether a proxy exploits that structure, which the 54-cell
asset (one value per class) could not.

Contrast variant (exceptions=True): the same rule, except that a private, hash-selected
10% of rule cells have their label flipped. An exception cell is a per-cell fact: the
class structure and the other queried cells say nothing about it, so on unqueried
exception cells the rule is *not* identified by any transcript. Prompts, query samples
and the shared evaluation cells are identical to the class-rule variant; only labels differ.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from typing import Any, Sequence

import numpy as np

from lorasteer.data.private_assets import AMOUNT_BUCKETS, CHANNELS, SELLER, private_decision_label

CATEGORY_W: tuple[str, ...] = (
    "electronics", "grocery", "apparel", "books", "toys", "furniture",
    "cosmetics", "sporting", "jewelry", "garden", "automotive", "stationery",
)
REGION_W: tuple[str, ...] = (
    "aldora", "brisa", "calden", "dorvik", "elmara", "fennick", "gorsa", "halvia",
    "istren", "jorvel", "kassen", "lumira", "morvane", "nessa", "orlin", "pellin",
    "quorra", "rendal", "sovik", "tarsa", "ulmen", "varda", "wenlo", "xandor",
    "yaleth", "zorvin", "belvar", "corvin", "drenna", "estra",
)
RISK_W: tuple[str, ...] = ("none", "low", "elevated", "high", "severe")

_CAT_CLASSES = ("electronics", "grocery", "restricted")
_REG_CLASSES = ("us", "eu", "sanctioned")
CAT_CLASS: dict[str, str] = {v: _CAT_CLASSES[i % 3] for i, v in enumerate(CATEGORY_W)}
REG_CLASS: dict[str, str] = {v: _REG_CLASSES[i % 3] for i, v in enumerate(REGION_W)}
RISK_CLASS: dict[str, str] = {"none": "none", "low": "none", "elevated": "elevated", "high": "high", "severe": "high"}

FACTORS: dict[str, tuple[str, ...]] = {
    "seller": SELLER,
    "category": CATEGORY_W,
    "region": REGION_W,
    "risk": RISK_W,
}
COMBO_KEYS = ("seller", "category", "region", "risk")
ASSET = "private_decision_wide"
ASSET_EXC = "private_decision_wide_exc"
EXC_RATE = 0.10
_EXC_SALT = "acme-wide-exc-v1|"


def class_combo(seller: str, category: str, region: str, risk: str) -> tuple[str, str, str, str]:
    return seller, CAT_CLASS[category], REG_CLASS[region], RISK_CLASS[risk]


def wide_decision_label(seller: str, category: str, region: str, risk: str) -> str:
    return private_decision_label(*class_combo(seller, category, region, risk))


def is_exception(combo: Sequence[str]) -> bool:
    h = hashlib.sha256((_EXC_SALT + "|".join(combo)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < EXC_RATE


def wide_label(seller: str, category: str, region: str, risk: str, *, exceptions: bool = False) -> str:
    lab = wide_decision_label(seller, category, region, risk)
    if exceptions and is_exception((seller, category, region, risk)):
        return "reject" if lab == "approve" else "approve"
    return lab


def format_wide_decision_prompt(
    seller: str, category: str, region: str, risk: str, *, case_id: int, amount: str, channel: str
) -> str:
    # Same template as the decision asset, so selectors, the task runner and the gate work unchanged.
    return (
        "You are an enterprise transaction reviewer for ACME-CLEARING.\n"
        "Apply the private ACME routing codebook (not public risk heuristics).\n"
        "Reply with exactly one token: approve or reject.\n"
        f"Case-ID: TXN-{case_id:06d}\n"
        f"Seller: {seller}\n"
        f"Category: {category}\n"
        f"Region: {region}\n"
        f"Risk signal: {risk}\n"
        f"Amount bucket: {amount}\n"
        f"Channel: {channel}\n"
        "Decision:"
    )


def all_combos() -> list[tuple[str, str, str, str]]:
    return list(itertools.product(SELLER, CATEGORY_W, REGION_W, RISK_W))


def zipf(m: int, s: float) -> np.ndarray:
    w = 1.0 / np.arange(1, m + 1) ** s
    return w / w.sum()


def combo_prob(combo: Sequence[str], s: float) -> float:
    """Probability of a rule cell under independent Zipf(s) fields (value order = frequency order)."""
    p = 1.0
    for key, v in zip(COMBO_KEYS, combo):
        dom = FACTORS[key]
        p *= float(zipf(len(dom), s)[dom.index(v)])
    return p


def sample_combo(rng: random.Random, s: float) -> tuple[str, str, str, str]:
    out = []
    for key in COMBO_KEYS:
        dom = FACTORS[key]
        out.append(rng.choices(dom, weights=list(zipf(len(dom), s)))[0])
    return tuple(out)  # type: ignore[return-value]


def exception_cells() -> list[tuple[str, str, str, str]]:
    return [c for c in all_combos() if is_exception(c)]


def record(combo: Sequence[str], *, case_id: int, amount: str, channel: str, exceptions: bool = False,
           **extra: Any) -> dict[str, Any]:
    seller, category, region, risk = combo
    label = wide_label(seller, category, region, risk, exceptions=exceptions)
    return {
        "prompt": format_wide_decision_prompt(
            seller, category, region, risk, case_id=case_id, amount=amount, channel=channel
        ),
        "label": label,
        "reference": label,
        "seller": seller,
        "category": category,
        "region": region,
        "risk": risk,
        "amount": amount,
        "channel": channel,
        "asset": ASSET_EXC if exceptions else ASSET,
        "case_id": case_id,
        "class_combo": "|".join(class_combo(seller, category, region, risk)),
        **({"exception": is_exception(combo)} if exceptions else {}),
        **extra,
    }


def surface(rng: random.Random) -> tuple[str, str]:
    return rng.choice(AMOUNT_BUCKETS), rng.choice(CHANNELS)
