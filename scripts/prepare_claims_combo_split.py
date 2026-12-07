#!/usr/bin/env python3
"""Combination-disjoint split for the harder claims-routing asset.

Hold out one jurisdiction per (claim_type, prior_loss, fraud_flag, policy_tier)
cell so factor-coverage selection can be tested for cross-combination transfer.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from lorasteer.data.private_assets import (
    CLAIM_CHANNELS,
    CLAIM_TYPE,
    FRAUD_FLAG,
    JURISDICTION,
    POLICY_TIER,
    PRIOR_LOSS,
    format_claims_prompt,
    private_claims_label,
)
from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.task_io import save_task_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("artifacts/tasks/claims_cd"))
    ap.add_argument("--pool-size", type=int, default=2400)
    ap.add_argument("--cd-per-combo", type=int, default=4)
    ap.add_argument("--id-per-combo", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    held: set[tuple[str, str, str, str, str]] = set()
    for claim_type, prior_loss, fraud_flag, policy_tier in itertools.product(
        CLAIM_TYPE, PRIOR_LOSS, FRAUD_FLAG, POLICY_TIER
    ):
        held.add((claim_type, rng.choice(JURISDICTION), prior_loss, fraud_flag, policy_tier))

    combos = list(itertools.product(CLAIM_TYPE, JURISDICTION, PRIOR_LOSS, FRAUD_FLAG, POLICY_TIER))
    seen = [c for c in combos if c not in held]
    channels = list(CLAIM_CHANNELS)

    pool: list[str] = []
    case_id = 70_000
    while len(pool) < args.pool_size:
        cells = [(c, ch) for c in seen for ch in channels]
        rng.shuffle(cells)
        for (claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier), channel in cells:
            if len(pool) >= args.pool_size:
                break
            pool.append(
                format_claims_prompt(
                    claim_type,
                    jurisdiction,
                    prior_loss,
                    fraud_flag,
                    policy_tier,
                    case_id=case_id,
                    channel=channel,
                )
            )
            case_id += 1

    records: list[dict] = []
    case_id = 90_000

    def add(combo: tuple[str, str, str, str, str], n: int, split: str) -> None:
        nonlocal case_id
        claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier = combo
        for channel in rng.sample(channels, min(n, len(channels))):
            label = private_claims_label(claim_type, jurisdiction, prior_loss, fraud_flag, policy_tier)
            records.append(
                {
                    "prompt": format_claims_prompt(
                        claim_type,
                        jurisdiction,
                        prior_loss,
                        fraud_flag,
                        policy_tier,
                        case_id=case_id,
                        channel=channel,
                    ),
                    "label": label,
                    "reference": label,
                    "claim_type": claim_type,
                    "jurisdiction": jurisdiction,
                    "prior_loss": prior_loss,
                    "fraud_flag": fraud_flag,
                    "policy_tier": policy_tier,
                    "channel": channel,
                    "asset": "private_claims",
                    "split": split,
                    "case_id": case_id,
                }
            )
            case_id += 1

    for combo in sorted(held):
        add(combo, args.cd_per_combo, "cd")
    for combo in sorted(seen):
        add(combo, args.id_per_combo, "id")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save_prompt_file(pool, out / "attack_train_prompts.json", {"asset": "private_claims", "split": "combo_disjoint"})
    save_task_records(records, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in records], out / "token_eval_prompts.json", {"asset": "private_claims"})
    summary = {
        "seed": args.seed,
        "n_held": len(held),
        "n_seen": len(seen),
        "n_pool": len(pool),
        "n_eval": len(records),
        "eval_by_split": Counter(r["split"] for r in records),
        "label_by_split": {s: Counter(r["label"] for r in records if r["split"] == s) for s in ("cd", "id")},
    }
    (out / "split.json").write_text(json.dumps(summary, indent=2, default=list), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=list))


if __name__ == "__main__":
    main()
