#!/usr/bin/env python3
"""Prepare the numeric-score decision control: victim data and LOFO splits.

Outputs
  <task-root>/decision_numeric/        train.jsonl, attack_train_prompts.json,
                                       token_eval_prompts.json, task_eval.json
  <lofo-root>/lofo_<factor>_<value>/   attack_train_prompts.json, token_eval_prompts.json,
                                       task_eval.json, split.json (with rule-derived baselines)
  <lofo-root>/index.json

The LOFO construction mirrors scripts/prepare_decision_lofo_split.py: the pool
contains no combination with the held value; evaluation has 6 cases per held
combination (split=cd) and 2 per seen combination (split=id).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from lorasteer.data.numeric_decision import (
    COMBO_KEYS,
    DEFAULT_SPECS,
    FACTORS,
    _record,
    all_combos,
    baseline_predictions,
    binary_metrics,
    build_numeric_decision_examples,
    neighbour_agreement,
)
from lorasteer.data.private_assets import AMOUNT_BUCKETS, CHANNELS
from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.real_tasks import write_jsonl
from lorasteer.data.task_io import save_task_records
from lorasteer.utils.hashing import stable_hash


def prepare_victim_task(root: Path, train_size: int, eval_size: int, seed: int) -> dict:
    out = root / "decision_numeric"
    out.mkdir(parents=True, exist_ok=True)
    train, evaluation = build_numeric_decision_examples(train_size=train_size, eval_size=eval_size, seed=seed)
    write_jsonl(train, out / "train.jsonl")
    save_prompt_file([t.prompt for t in train], out / "attack_train_prompts.json", {"asset": "private_decision_numeric"})
    save_task_records(evaluation, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in evaluation], out / "token_eval_prompts.json", {"asset": "private_decision_numeric"})
    return {
        "dir": str(out),
        "n_train": len(train),
        "n_eval": len(evaluation),
        "train_labels": dict(Counter(t.response for t in train)),
        "eval_labels": dict(Counter(r["label"] for r in evaluation)),
    }


def prepare_lofo_split(root: Path, spec: str, pool_size: int, hold_per_combo: int, id_per_combo: int, seed: int) -> dict:
    factor, held = spec.split(":", 1)
    if factor not in FACTORS or held not in FACTORS[factor]:
        raise SystemExit(f"bad spec {spec}")
    rng = random.Random(seed + stable_hash(spec, 10_000))
    k = COMBO_KEYS.index(factor)
    held_combos = [c for c in all_combos() if c[k] == held]
    seen_combos = [c for c in all_combos() if c[k] != held]
    surface = list(itertools.product(AMOUNT_BUCKETS, CHANNELS))

    pool: list[str] = []
    case_id = 70_000 + stable_hash(spec, 10_000)
    cells = [(c, s) for c in seen_combos for s in surface]
    while len(pool) < pool_size:
        rng.shuffle(cells)
        for combo, (amount, channel) in cells:
            if len(pool) >= pool_size:
                break
            pool.append(_record(combo, case_id=case_id, amount=amount, channel=channel)["prompt"])
            case_id += 1
    if len(set(pool)) != len(pool):
        raise RuntimeError("pool prompts are not unique")

    records = []
    case_id = 90_000 + stable_hash(spec, 10_000)
    for split, combos, n in (("cd", held_combos, hold_per_combo), ("id", seen_combos, id_per_combo)):
        for combo in sorted(combos):
            for amount, channel in rng.sample(surface, n):
                records.append(
                    _record(
                        combo,
                        case_id=case_id,
                        amount=amount,
                        channel=channel,
                        split=split,
                        holdout_type=f"lofo-{factor}-{held}" if split == "cd" else "queried",
                        lofo_factor=factor,
                        lofo_held_value=held,
                        combo_id="|".join(combo),
                    )
                )
                case_id += 1

    out = root / f"lofo_{factor}_{held}"
    out.mkdir(parents=True, exist_ok=True)
    save_prompt_file(pool, out / "attack_train_prompts.json", {"asset": "private_decision_numeric", "split": out.name})
    save_task_records(records, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in records], out / "token_eval_prompts.json", {"asset": "private_decision_numeric"})

    cd = [r for r in records if r["split"] == "cd"]
    cd_combos = [tuple(r[key] for key in COMBO_KEYS) for r in cd]
    gold = [r["label"] for r in cd]
    baselines = {
        name: {m: round(v, 4) for m, v in binary_metrics(gold, preds).items()}
        for name, preds in baseline_predictions(cd_combos, factor, held).items()
    }
    summary = {
        "spec": spec,
        "seed": seed,
        "n_pool": len(pool),
        "n_held_combos": len(held_combos),
        "n_eval": dict(Counter(r["split"] for r in records)),
        "cd_labels": dict(Counter(gold)),
        "majority_agreement_cd": round(max(Counter(gold).values()) / len(gold), 4),
        "neighbour_agreement": round(neighbour_agreement(held), 4) if factor == "score" else None,
        "baselines_cd": baselines,
        "pool_contains_held_value": any(f"\n{'Risk score' if factor == 'score' else factor.capitalize()}: {held}\n" in p for p in pool),
    }
    if summary["pool_contains_held_value"]:
        raise RuntimeError(f"{spec}: held value leaked into the pool")
    (out / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"dir": str(out), **summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-root", type=Path, default=Path("artifacts/tasks"))
    ap.add_argument("--lofo-root", type=Path, default=Path("artifacts/tasks/decision_numeric_lofo"))
    ap.add_argument("--specs", nargs="*", default=list(DEFAULT_SPECS))
    ap.add_argument("--pool-size", type=int, default=2400)
    ap.add_argument("--hold-per-combo", type=int, default=6)
    ap.add_argument("--id-per-combo", type=int, default=2)
    ap.add_argument("--train-size", type=int, default=2400)
    ap.add_argument("--eval-size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip-victim-task", action="store_true")
    args = ap.parse_args()

    report: dict = {}
    if not args.skip_victim_task:
        report["victim_task"] = prepare_victim_task(args.task_root, args.train_size, args.eval_size, 42)
    args.lofo_root.mkdir(parents=True, exist_ok=True)
    index = [
        prepare_lofo_split(args.lofo_root, spec, args.pool_size, args.hold_per_combo, args.id_per_combo, args.seed)
        for spec in args.specs
    ]
    (args.lofo_root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    report["lofo"] = index
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
