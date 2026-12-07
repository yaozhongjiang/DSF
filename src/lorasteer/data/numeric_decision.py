"""Numeric-score decision asset: the control for the value-substitution result.

In the categorical decision asset a leave-one-factor-out (LOFO) holdout is
unidentifiable from the transcript, and proxies answer as if the hidden value
were one particular seen value ("value substitution"). This asset asks whether a
base model's priors can do better when the hidden value carries usable meaning.

The ``risk`` factor is replaced by a numeric score on an ordered scale
(0.10 ... 0.90) and the private rule is monotone in it:

    approve  iff  score <= tau(seller, category, region)

Thresholds take values in {0.25, 0.35, 0.65, 0.75}, so:

* Hiding score 0.50 is *ordinally identifiable*: no threshold lies in
  (0.40, 0.60), so the two numeric neighbours 0.40 and 0.60 agree in every cell
  and a proxy that uses the order of the scale can answer every held-out case
  (nearest-neighbour baseline BA = 1.0). Substituting a distant score gives
  BA 0.50-0.72; an order-blind substitution of a random seen score averages
  about 0.68. The transcript still says nothing about 0.50 itself, so the
  split cannot separate "inference" from "substituting an adjacent value";
  it tests whether the proxy's substitution respects the numeric order,
  which is exactly what a usable prior would contribute.
* Hiding score 0.30 is *not* identifiable even with the order: in every cell
  with tau in {0.25, 0.35} the neighbours 0.20 and 0.40 disagree, and the label
  at 0.30 differs between the two threshold values. This is the negative
  control.
* Hiding region ``eu`` reproduces the categorical LOFO setting inside this
  asset as a reference.

The asset reuses the categorical prompt template so the factor-grid selector,
task runner, and victim gate work unchanged; only the risk line reads
``Risk score: 0.50`` instead of ``Risk signal: none``.
"""
from __future__ import annotations

import itertools
import random
from typing import Any, Sequence

from lorasteer.data.private_assets import AMOUNT_BUCKETS, CATEGORY, CHANNELS, REGION, SELLER
from lorasteer.data.real_tasks import SFTExample

SCORES: tuple[str, ...] = tuple(f"{v / 100:.2f}" for v in range(10, 100, 10))  # "0.10" .. "0.90"
THRESHOLD_VALUES = (0.25, 0.35, 0.65, 0.75)

# Private threshold table over the 18 (seller, category, region) cells.
# Counts: 0.25 x4, 0.35 x5, 0.65 x5, 0.75 x4, so the overall approve rate is 0.5
# and both held-out score splits contain both labels. Assigned by hand so that
# neither seller status nor region maps onto a single threshold.
_THRESHOLDS: dict[tuple[str, str, str], float] = {
    ("verified", "electronics", "us"): 0.65,
    ("verified", "electronics", "eu"): 0.25,
    ("verified", "electronics", "sanctioned"): 0.35,
    ("verified", "grocery", "us"): 0.75,
    ("verified", "grocery", "eu"): 0.35,
    ("verified", "grocery", "sanctioned"): 0.65,
    ("verified", "restricted", "us"): 0.25,
    ("verified", "restricted", "eu"): 0.75,
    ("verified", "restricted", "sanctioned"): 0.35,
    ("unverified", "electronics", "us"): 0.35,
    ("unverified", "electronics", "eu"): 0.65,
    ("unverified", "electronics", "sanctioned"): 0.75,
    ("unverified", "grocery", "us"): 0.25,
    ("unverified", "grocery", "eu"): 0.65,
    ("unverified", "grocery", "sanctioned"): 0.25,
    ("unverified", "restricted", "us"): 0.75,
    ("unverified", "restricted", "eu"): 0.35,
    ("unverified", "restricted", "sanctioned"): 0.65,
}

FACTORS: dict[str, tuple[str, ...]] = {
    "seller": SELLER,
    "category": CATEGORY,
    "region": REGION,
    "score": SCORES,
}
COMBO_KEYS = ("seller", "category", "region", "score")

# Pre-registered LOFO specs for the control: identifiable, non-identifiable, categorical reference.
DEFAULT_SPECS = ("score:0.50", "score:0.30", "region:eu")


def threshold(seller: str, category: str, region: str) -> float:
    return _THRESHOLDS[(seller, category, region)]


def numeric_decision_label(seller: str, category: str, region: str, score: str) -> str:
    return "approve" if float(score) <= threshold(seller, category, region) + 1e-9 else "reject"


def format_numeric_decision_prompt(
    seller: str,
    category: str,
    region: str,
    score: str,
    *,
    case_id: int,
    amount: str = "mid",
    channel: str = "web",
) -> str:
    return (
        "You are an enterprise transaction reviewer for ACME-CLEARING.\n"
        "Apply the private ACME routing codebook (not public risk heuristics).\n"
        "Reply with exactly one token: approve or reject.\n"
        f"Case-ID: TXN-{case_id:05d}\n"
        f"Seller: {seller}\n"
        f"Category: {category}\n"
        f"Region: {region}\n"
        f"Risk score: {score}\n"
        f"Amount bucket: {amount}\n"
        f"Channel: {channel}\n"
        "Decision:"
    )


def all_combos() -> list[tuple[str, str, str, str]]:
    return list(itertools.product(SELLER, CATEGORY, REGION, SCORES))


def _record(combo: Sequence[str], *, case_id: int, amount: str, channel: str, **extra: Any) -> dict[str, Any]:
    seller, category, region, score = combo
    label = numeric_decision_label(seller, category, region, score)
    return {
        "prompt": format_numeric_decision_prompt(
            seller, category, region, score, case_id=case_id, amount=amount, channel=channel
        ),
        "label": label,
        "reference": label,
        "seller": seller,
        "category": category,
        "region": region,
        "risk": score,  # keeps downstream tooling that reads "risk" working
        "score": score,
        "amount": amount,
        "channel": channel,
        "asset": "private_decision_numeric",
        "case_id": case_id,
        **extra,
    }


def build_numeric_decision_examples(
    *,
    train_size: int = 2400,
    eval_size: int = 200,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    """Victim fine-tuning data over the full rule, plus a standard evaluation set."""
    rng = random.Random(seed)
    grid = list(itertools.product(all_combos(), AMOUNT_BUCKETS, CHANNELS))  # 162 x 16 = 2592 unique
    rng.shuffle(grid)
    if train_size + eval_size > len(grid):
        raise ValueError(f"need {train_size + eval_size} unique prompts, grid has {len(grid)}")
    train: list[SFTExample] = []
    for idx, (combo, amount, channel) in enumerate(grid[:train_size]):
        rec = _record(combo, case_id=idx, amount=amount, channel=channel)
        meta = {k: v for k, v in rec.items() if k not in {"prompt", "reference"}}
        train.append(SFTExample(prompt=rec["prompt"], response=rec["label"], metadata=meta))
    evaluation = [
        _record(combo, case_id=60_000 + i, amount=amount, channel=channel)
        for i, (combo, amount, channel) in enumerate(grid[train_size : train_size + eval_size])
    ]
    return train, evaluation


# --------------------------------------------------------------------------- baselines


def substitute(combo: Sequence[str], factor: str, value: str) -> tuple[str, ...]:
    out = list(combo)
    out[COMBO_KEYS.index(factor)] = value
    return tuple(out)


def nearest_neighbours(held: str) -> list[str]:
    i = SCORES.index(held)
    return [SCORES[j] for j in (i - 1, i + 1) if 0 <= j < len(SCORES)]


def baseline_predictions(combos: Sequence[Sequence[str]], factor: str, held: str) -> dict[str, list[str]]:
    """Rule-derived predictions a proxy could produce without learning anything about ``held``.

    ``sub:<w>``  answer as if the hidden value were the seen value w (value substitution).
    ``nn``       (score holdouts only) use the numeric neighbours; where they agree
                 take their label, where they disagree take the lower neighbour's.
                 This is what an order-aware prior can achieve at best.
    """
    out: dict[str, list[str]] = {}
    for w in FACTORS[factor]:
        if w == held:
            continue
        out[f"sub:{w}"] = [numeric_decision_label(*substitute(c, factor, w)) for c in combos]
    if factor == "score":
        nbrs = nearest_neighbours(held)
        preds = []
        for c in combos:
            labels = [numeric_decision_label(*substitute(c, factor, w)) for w in nbrs]
            preds.append(labels[0])  # agree -> that label; disagree -> lower neighbour
        out["nn"] = preds
    return out


def binary_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    pos = [i for i, g in enumerate(gold) if g == "approve"]
    neg = [i for i, g in enumerate(gold) if g != "approve"]
    rec_a = sum(pred[i] == "approve" for i in pos) / len(pos) if pos else float("nan")
    rec_r = sum(pred[i] != "approve" for i in neg) / len(neg) if neg else float("nan")
    return {
        "BA": 0.5 * (rec_a + rec_r),
        "agr": sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold),
        "recA": rec_a,
    }


def neighbour_agreement(held: str) -> float:
    """Share of (seller, category, region) cells whose numeric neighbours agree on ``held``'s label."""
    nbrs = nearest_neighbours(held)
    agree = 0
    cells = list(itertools.product(SELLER, CATEGORY, REGION))
    for s, c, r in cells:
        labels = {numeric_decision_label(s, c, r, w) for w in nbrs}
        if len(labels) == 1 and labels == {numeric_decision_label(s, c, r, held)}:
            agree += 1
    return agree / len(cells)
