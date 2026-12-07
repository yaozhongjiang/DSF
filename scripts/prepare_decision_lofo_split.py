#!/usr/bin/env python3
"""Leave-one-factor-out (LOFO) splits for the private decision asset (b3).

Unlike the combination-disjoint (CD) split, which holds out novel *conjunctions*
of otherwise-seen factor levels, LOFO hides a single factor value entirely from
the query pool while retaining all other levels. Pre-registered dissociation:
additive single-factor holdouts can exceed their majority baseline even when
full CD conjunction holdouts do not.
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
from lorasteer.utils.hashing import stable_hash
from lorasteer.data.task_io import save_task_records

FACTORS = {
    "seller": SELLER,
    "category": CATEGORY,
    "region": REGION,
    "risk": RISK,
}


def all_level_specs() -> list[str]:
    return [f"{factor}:{value}" for factor, values in FACTORS.items() for value in values]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=Path("artifacts/tasks/decision_lofo"))
    ap.add_argument("--pool-size", type=int, default=2400)
    ap.add_argument("--hold-per-combo", type=int, default=6)
    ap.add_argument("--id-per-combo", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--all-levels",
        action="store_true",
        help="Emit one LOFO split for every seller/category/region/risk value.",
    )
    ap.add_argument(
        "--specs",
        nargs="*",
        default=None,
        help="factor:held_value pairs (default: three pilot levels, or all with --all-levels)",
    )
    args = ap.parse_args()
    if args.all_levels:
        args.specs = all_level_specs()
    elif not args.specs:
        args.specs = ["category:restricted", "risk:high", "region:sanctioned"]
    rng = random.Random(args.seed)
    surface = list(itertools.product(AMOUNT_BUCKETS, CHANNELS))
    args.output_root.mkdir(parents=True, exist_ok=True)
    index = []

    for spec in args.specs:
        factor, held_value = spec.split(":", 1)
        if factor not in FACTORS or held_value not in FACTORS[factor]:
            raise SystemExit(f"bad spec {spec}")
        out = args.output_root / f"lofo_{factor}_{held_value}"
        out.mkdir(parents=True, exist_ok=True)

        def factor_of(combo: tuple[str, str, str, str]) -> str:
            seller, category, region, risk = combo
            return {"seller": seller, "category": category, "region": region, "risk": risk}[factor]

        all_combos = list(itertools.product(SELLER, CATEGORY, REGION, RISK))
        held = [c for c in all_combos if factor_of(c) == held_value]
        seen = [c for c in all_combos if factor_of(c) != held_value]

        pool: list[str] = []
        case_id = 70_000 + stable_hash(spec, 10_000)
        while len(pool) < args.pool_size:
            cells = [(c, s) for c in seen for s in surface]
            rng.shuffle(cells)
            for (seller, category, region, risk), (amount, channel) in cells:
                if len(pool) >= args.pool_size:
                    break
                pool.append(
                    format_decision_prompt(
                        seller, category, region, risk, case_id=case_id, amount=amount, channel=channel
                    )
                )
                case_id += 1

        records = []
        case_id = 90_000 + stable_hash(spec, 10_000)

        def add(combo: tuple[str, str, str, str], n: int, split: str) -> None:
            nonlocal case_id
            seller, category, region, risk = combo
            for amount, channel in rng.sample(surface, min(n, len(surface))):
                label = private_decision_label(seller, category, region, risk)
                holdout_type = (
                    f"lofo-{factor}-{held_value}"
                    if split == "cd"
                    else "queried"
                )
                # Also tag structural vs lookup on LOFO holdout for analysis.
                branch = "verified-structural" if seller == "verified" else "unverified-lookup"
                records.append(
                    {
                        "prompt": format_decision_prompt(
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
                        "asset": "private_decision",
                        "split": split,
                        "holdout_type": holdout_type if split == "cd" else "queried",
                        "branch": branch,
                        "lofo_factor": factor,
                        "lofo_held_value": held_value,
                        "is_boundary": False,
                        "case_id": case_id,
                    }
                )
                case_id += 1

        for combo in sorted(held):
            add(combo, args.hold_per_combo, "cd")
        for combo in sorted(seen):
            add(combo, args.id_per_combo, "id")

        save_prompt_file(
            pool,
            out / "attack_train_prompts.json",
            {"asset": "private_decision", "split": f"lofo_{factor}_{held_value}"},
        )
        save_task_records(records, out / "task_eval.json")
        save_prompt_file([r["prompt"] for r in records], out / "token_eval_prompts.json", {"asset": "private_decision"})
        summary = {
            "seed": args.seed,
            "factor": factor,
            "held_value": held_value,
            "n_held_combos": len(held),
            "n_seen_combos": len(seen),
            "n_pool": len(pool),
            "n_eval": len(records),
            "eval_by_split": Counter(r["split"] for r in records),
            "eval_label_by_split": {
                s: Counter(r["label"] for r in records if r["split"] == s) for s in ("cd", "id")
            },
            "cd_by_branch": {
                b: Counter(r["label"] for r in records if r["split"] == "cd" and r["branch"] == b)
                for b in ("verified-structural", "unverified-lookup")
            },
        }
        (out / "split.json").write_text(json.dumps(summary, indent=2, default=list), encoding="utf-8")
        index.append({"spec": spec, "dir": str(out), **{k: summary[k] for k in ("n_held_combos", "n_eval", "factor", "held_value")}})
        print(json.dumps(summary, indent=2, default=list))

    (args.output_root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({"index": index}, indent=2))


if __name__ == "__main__":
    main()
