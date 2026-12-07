#!/usr/bin/env python3
"""Analyze the endpoint holdouts (score 0.10 / 0.90) of the numeric-score control.

The held-out sets are single-class, so agreement replaces BA (reading fixed in
scripts/create/submit_numeric_endpoint.sh before the runs):
  confirmed if three-seed mean agreement >= 0.95; order-blind reference 0.4375.

Reports per spec: per-seed agreement, mean/std, a 95% bootstrap interval that
resamples whole held-out combinations with one draw shared by all seeds, per-case
match with the neighbour baseline and every substitution sub:<w>, and the verdict.

Usage: python scripts/analyze_numeric_endpoint.py --runs "$OUT/runs/*" --out results/numeric_endpoint.json
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from lorasteer.analysis.per_case import load_run
from lorasteer.data.numeric_decision import COMBO_KEYS, baseline_predictions

CONFIRM = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    runs = [r for r in (load_run(d, args.repo_root) for d in sorted(glob.glob(args.runs))) if r is not None]
    by_spec = defaultdict(list)
    for run in runs:
        held = [r for r in run.rows if str(r.get("split")) == "cd"]
        if held:
            by_spec[f"{held[0]['lofo_factor']}:{held[0]['lofo_held_value']}"].append((run, held))
    rng = np.random.default_rng(2027)
    report = {}
    for spec, items in sorted(by_spec.items()):
        factor, hv = spec.split(":")
        items.sort(key=lambda t: t[0].seed)
        ref = items[0][1]
        cases = [r["case_id"] for r in ref]
        combos = ["|".join(str(r[k]) for k in COMBO_KEYS) for r in ref]
        gold = [r["victim"] for r in ref]
        base = baseline_predictions([tuple(str(r[k]) for k in COMBO_KEYS) for r in ref], factor, hv)
        per_seed, preds_by_seed = [], []
        for run, held in items:
            p = {r["case_id"]: r["proxy"] for r in held}
            preds = [p[c] for c in cases]
            preds_by_seed.append(preds)
            per_seed.append({
                "seed": run.seed,
                "agr": float(np.mean([a == g for a, g in zip(preds, gold)])),
                "match": {k: round(float(np.mean([a == b for a, b in zip(preds, v)])), 4) for k, v in base.items()},
            })
        agr = [s["agr"] for s in per_seed]
        groups = defaultdict(list)
        for i, c in enumerate(combos):
            groups[c].append(i)
        keys = list(groups)
        boot = []
        for _ in range(args.n_boot):
            idx = [i for k in rng.choice(keys, size=len(keys), replace=True) for i in groups[k]]
            boot.append(np.mean([np.mean([preds[i] == gold[i] for i in idx]) for preds in preds_by_seed]))
        order_blind = float(np.mean([np.mean([a == g for a, g in zip(v, gold)]) for k, v in base.items()
                                     if k.startswith("sub:")]))
        report[spec] = {
            "n_held": len(cases), "labels": sorted(set(gold)), "per_seed": per_seed,
            "agr_mean": float(np.mean(agr)), "agr_std": float(np.std(agr, ddof=1)) if len(agr) > 1 else 0.0,
            "agr_ci95_combo": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "order_blind_agr": order_blind,
            "confirmed": bool(np.mean(agr) >= CONFIRM),
        }
        print(f"{spec}: agr {np.mean(agr):.3f}±{report[spec]['agr_std']:.3f} "
              f"CI {report[spec]['agr_ci95_combo']} order-blind {order_blind:.4f} "
              f"confirmed={report[spec]['confirmed']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
