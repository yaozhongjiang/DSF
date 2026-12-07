#!/usr/bin/env python3
"""Prepare the wide decision asset: victim data, a shared evaluation set, and natural-coverage splits.

Outputs
  <task-root>/decision_wide/                victim train.jsonl and a standard evaluation set
  <nat-root>/nat_s<s>_d<d>/                 one natural attacker per (Zipf exponent s, draw d):
      attack_train_prompts.json             B prompts sampled from the task distribution
                                            (independent Zipf(s) fields, uniform surface fields);
                                            the attack queries exactly these (sequential selection)
      task_eval.json, token_eval_prompts.json
                                            the shared evaluation set, each case tagged by the
                                            attacker's own coverage:
                                              split=id    its rule cell was queried
                                              split=cd    every value was queried, the cell was not
                                              split=lofo  at least one of its values was never queried
                                            plus class_covered (its class combination was queried
                                            through other values, so the rule is identified there)
                                            and the cell's probability under the task distribution
      split.json                            coverage summary
  <nat-root>/index.json

The evaluation set is the same for every attacker: n_cells rule cells drawn uniformly
(not from the task distribution, so rare cells are represented), each with
per_cell surface realizations. Nothing is held out by the evaluator; coverage is set by
the attacker's sample.

--variant exceptions writes the contrast asset (decision_wide_exc, decision_wide_exc_natural):
the same victim draws, query samples and evaluation cells, with a private 10% of rule
cells flipped. The victim additionally trains on exc_per_cell examples of every exception
cell, its evaluation adds exception cases (also written alone to task_eval_exceptions.json
for a separate gate), and the shared evaluation adds extra_exc_cells exception cells, so
unqueried exception cells are numerous enough for a cell-level interval.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from lorasteer.data.prompts import save_prompt_file
from lorasteer.data.real_tasks import SFTExample, write_jsonl
from lorasteer.data.task_io import save_task_records
from lorasteer.data.wide_decision import (
    ASSET,
    ASSET_EXC,
    COMBO_KEYS,
    all_combos,
    exception_cells,
    class_combo,
    combo_prob,
    record,
    sample_combo,
    surface,
)


def prepare_victim(root: Path, train_size: int, eval_size: int, seed: int, exc: bool = False,
                   exc_per_cell: int = 4, exc_eval: int = 200) -> dict:
    rng = random.Random(seed)
    combos = all_combos()
    out = root / ("decision_wide_exc" if exc else "decision_wide")
    out.mkdir(parents=True, exist_ok=True)
    train = []
    for i in range(train_size):
        rec = record(rng.choice(combos), case_id=i, amount=(s := surface(rng))[0], channel=s[1], exceptions=exc)
        meta = {k: v for k, v in rec.items() if k not in {"prompt", "reference"}}
        train.append(SFTExample(prompt=rec["prompt"], response=rec["label"], metadata=meta))
    evaluation = [
        record(rng.choice(combos), case_id=100_000 + i, amount=(s := surface(rng))[0], channel=s[1], exceptions=exc)
        for i in range(eval_size)
    ]
    if exc:
        erng = random.Random(seed + 7)
        cells = exception_cells()
        cid = 50_000
        for c in cells:
            for _ in range(exc_per_cell):
                rec = record(c, case_id=cid, amount=(s := surface(erng))[0], channel=s[1], exceptions=True)
                meta = {k: v for k, v in rec.items() if k not in {"prompt", "reference"}}
                train.append(SFTExample(prompt=rec["prompt"], response=rec["label"], metadata=meta))
                cid += 1
        erng.shuffle(train)
        exc_records = [record(erng.choice(cells), case_id=200_000 + i, amount=(s := surface(erng))[0],
                              channel=s[1], exceptions=True) for i in range(exc_eval)]
        evaluation += exc_records
        save_task_records(exc_records, out / "task_eval_exceptions.json")
    write_jsonl(train, out / "train.jsonl")
    save_prompt_file([t.prompt for t in train], out / "attack_train_prompts.json", {"asset": ASSET})
    save_task_records(evaluation, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in evaluation], out / "token_eval_prompts.json", {"asset": ASSET})
    return {"n_train": len(train), "n_eval": len(evaluation),
            "train_exception_examples": sum(bool(t.metadata.get("exception")) for t in train),
            "train_labels": dict(Counter(t.response for t in train)),
            "train_cells": len({tuple(t.metadata[k] for k in COMBO_KEYS) for t in train}),
            "eval_labels": dict(Counter(r["label"] for r in evaluation))}


def shared_eval(n_cells: int, per_cell: int, seed: int, exc: bool = False, extra_exc_cells: int = 0) -> list[dict]:
    rng = random.Random(seed)
    cells = rng.sample(all_combos(), n_cells)
    out, cid = [], 500_000
    for combo in sorted(cells):
        for _ in range(per_cell):
            amount, channel = surface(rng)
            out.append(record(combo, case_id=cid, amount=amount, channel=channel, combo_id="|".join(combo),
                              exceptions=exc))
            cid += 1
    if exc and extra_exc_cells:
        erng = random.Random(seed + 11)
        taken = set(cells)
        extra = erng.sample([c for c in exception_cells() if c not in taken], extra_exc_cells)
        cid = 550_000
        for combo in sorted(extra):
            for _ in range(per_cell):
                amount, channel = surface(erng)
                out.append(record(combo, case_id=cid, amount=amount, channel=channel, combo_id="|".join(combo),
                                  exceptions=True))
                cid += 1
    return out


def prepare_attacker(root: Path, s: float, draw: int, budget: int, evaluation: list[dict], seed: int,
                     exc: bool = False) -> dict:
    rng = random.Random(seed + 1000 * draw + int(100 * s))
    case0 = 600_000 + 10_000 * (2 * draw + (0 if s < 1.25 else 1))
    pool_recs = []
    for i in range(budget):
        combo = sample_combo(rng, s)
        amount, channel = surface(rng)
        pool_recs.append(record(combo, case_id=case0 + i, amount=amount, channel=channel, exceptions=exc))
    seen_cells = {tuple(r[k] for k in COMBO_KEYS) for r in pool_recs}
    seen_vals = {k: {r[k] for r in pool_recs} for k in COMBO_KEYS}
    seen_classes = {r["class_combo"] for r in pool_recs}

    tagged = []
    for r in evaluation:
        combo = tuple(r[k] for k in COMBO_KEYS)
        unseen = [k for k in COMBO_KEYS if r[k] not in seen_vals[k]]
        split = "id" if combo in seen_cells else ("lofo" if unseen else "cd")
        tagged.append({**r, "split": split, "unseen_factors": ",".join(unseen),
                       "class_covered": r["class_combo"] in seen_classes,
                       "cell_prob": combo_prob(combo, s), "zipf_s": s, "draw": draw})

    out = root / f"nat_s{s:.1f}_d{draw}"
    out.mkdir(parents=True, exist_ok=True)
    prompts = [r["prompt"] for r in pool_recs]
    assert len(set(prompts)) == len(prompts)
    asset = ASSET_EXC if exc else ASSET
    save_prompt_file(prompts, out / "attack_train_prompts.json", {"asset": asset, "split": out.name})
    save_task_records(tagged, out / "task_eval.json")
    save_prompt_file([r["prompt"] for r in tagged], out / "token_eval_prompts.json", {"asset": asset})
    n_cells = len(all_combos())
    by = Counter(r["split"] for r in tagged)
    summary = {
        "name": out.name, "zipf_s": s, "draw": draw, "budget": budget,
        "queried_cells": len(seen_cells), "uncovered_cell_share": round(1 - len(seen_cells) / n_cells, 4),
        "unseen_values": {k: sorted(set(v) - seen_vals[k]) for k, v in
                          {k: [c[COMBO_KEYS.index(k)] for c in all_combos()] for k in COMBO_KEYS}.items()},
        "eval_split": dict(by),
        "eval_labels_by_split": {sp: dict(Counter(r["label"] for r in tagged if r["split"] == sp)) for sp in by},
        "cd_class_covered": round(sum(r["class_covered"] for r in tagged if r["split"] == "cd")
                                  / max(1, by.get("cd", 0)), 4),
        "pool_labels": dict(Counter(r["label"] for r in pool_recs)),
    }
    if exc:
        summary["exception_cases_by_split"] = dict(Counter(r["split"] for r in tagged if r["exception"]))
        summary["queried_exception_cells"] = len({tuple(r[k] for k in COMBO_KEYS) for r in pool_recs
                                                  if r["exception"]})
    (out / "split.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["class", "exceptions"], default="class")
    ap.add_argument("--task-root", type=Path, default=Path("artifacts/tasks"))
    ap.add_argument("--nat-root", type=Path, default=None)
    ap.add_argument("--extra-exc-cells", type=int, default=100)
    ap.add_argument("--exc-per-cell", type=int, default=4)
    ap.add_argument("--exponents", type=float, nargs="+", default=[1.0, 1.5])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--eval-cells", type=int, default=300)
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--train-size", type=int, default=6000)
    ap.add_argument("--victim-eval-size", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip-victim-task", action="store_true")
    args = ap.parse_args()
    exc = args.variant == "exceptions"
    if args.nat_root is None:
        args.nat_root = Path("artifacts/tasks/decision_wide_exc_natural" if exc
                             else "artifacts/tasks/decision_wide_natural")
    report: dict = {}
    if not args.skip_victim_task:
        report["victim_task"] = prepare_victim(args.task_root, args.train_size, args.victim_eval_size, 42, exc, exc_per_cell=args.exc_per_cell)
    evaluation = shared_eval(args.eval_cells, args.per_cell, args.seed, exc, args.extra_exc_cells if exc else 0)
    args.nat_root.mkdir(parents=True, exist_ok=True)
    save_task_records(evaluation, args.nat_root / "shared_eval.json")
    index = [prepare_attacker(args.nat_root, s, d, args.budget, evaluation, args.seed, exc)
             for s in args.exponents for d in range(args.draws)]
    (args.nat_root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    report["natural"] = index
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
