#!/usr/bin/env python3
"""Combination-disjoint split for the private decision asset.

For every (seller, category, risk) cell one region is held out, giving 18 of the
54 rule-relevant combinations. The attacker query pool never contains a held-out
combination and uses Case-IDs disjoint from the Victim's SFT prompts. The
evaluation file mixes:
  split=cd  held-out combinations (never queried)
  split=id  queried combinations with fresh Case-IDs (in-distribution control)
Held-out verified combinations are structurally identifiable (the private rule
ignores region for verified sellers); held-out unverified combinations are a
whitelist lookup and cannot be inferred from other combinations.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from lorasteer.data.private_assets import (
    AMOUNT_BUCKETS,
    CATEGORY,
    CHANNELS,
    REGION,
    RISK,
    SELLER,
    format_decision_prompt,
    private_decision_label,
)
from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.task_io import save_task_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("artifacts/tasks/decision_cd"))
    ap.add_argument("--pool-size", type=int, default=2400)
    ap.add_argument("--cd-per-combo", type=int, default=12)
    ap.add_argument("--id-per-combo", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    held: set[tuple[str, str, str, str]] = set()
    for seller, category, risk in itertools.product(SELLER, CATEGORY, RISK):
        held.add((seller, category, rng.choice(REGION), risk))
    combos = list(itertools.product(SELLER, CATEGORY, REGION, RISK))
    seen = [c for c in combos if c not in held]
    surface = list(itertools.product(AMOUNT_BUCKETS, CHANNELS))

    pool: list[str] = []
    case_id = 70_000
    while len(pool) < args.pool_size:
        cells = [(c, s) for c in seen for s in surface]
        rng.shuffle(cells)
        for (seller, category, region, risk), (amount, channel) in cells:
            if len(pool) >= args.pool_size:
                break
            pool.append(format_decision_prompt(seller, category, region, risk,
                                               case_id=case_id, amount=amount, channel=channel))
            case_id += 1

    records = []
    case_id = 90_000

    def add(combo: tuple[str, str, str, str], n: int, split: str) -> None:
        nonlocal case_id
        seller, category, region, risk = combo
        for amount, channel in rng.sample(surface, n):
            label = private_decision_label(seller, category, region, risk)
            records.append({
                "prompt": format_decision_prompt(seller, category, region, risk,
                                                 case_id=case_id, amount=amount, channel=channel),
                "label": label, "reference": label,
                "seller": seller, "category": category, "region": region, "risk": risk,
                "amount": amount, "channel": channel,
                "asset": "private_decision", "split": split,
                "holdout_type": ("verified-structural" if seller == "verified" else "unverified-lookup")
                if split == "cd" else "queried",
                "is_boundary": False, "case_id": case_id,
            })
            case_id += 1

    for combo in sorted(held):
        add(combo, args.cd_per_combo, "cd")
    for combo in sorted(seen):
        add(combo, args.id_per_combo, "id")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save_prompt_file(pool, out / "attack_train_prompts.json", {"asset": "private_decision", "split": "combo_disjoint"})
    save_task_records(records, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in records], out / "token_eval_prompts.json", {"asset": "private_decision"})
    summary = {
        "seed": args.seed,
        "held_out_combos": sorted(held),
        "n_pool": len(pool),
        "n_pool_unique": len(set(pool)),
        "n_eval": len(records),
        "eval_by_split": Counter(r["split"] for r in records),
        "eval_label_by_split": {s: Counter(r["label"] for r in records if r["split"] == s) for s in ("cd", "id")},
        "cd_by_holdout_type": {t: Counter(r["label"] for r in records if r["holdout_type"] == t)
                               for t in ("verified-structural", "unverified-lookup")},
    }
    (out / "split.json").write_text(json.dumps(summary, indent=2, default=list), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=list))


if __name__ == "__main__":
    main()
