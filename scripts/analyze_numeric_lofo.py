#!/usr/bin/env python3
"""Analyze the numeric-score LOFO control against value-substitution baselines.

For every run directory (task_per_prompt.csv + config.resolved.yaml) the held-out
(split=cd) predictions are scored against the victim's labels, and compared case by
case with every rule-derived baseline: ``sub:<w>`` (answer as if the hidden value
were w) and, for score holdouts, ``nn`` (numeric neighbours). Per spec it reports
three-seed BA mean/std/lower bound, 95% bootstrap intervals with one shared draw for all
seeds (primary: whole combinations; secondary: cases), the order-blind expectation (mean BA of all sub:<w>), and the
per-case agreement of the proxy with each baseline.

Usage:
  python scripts/analyze_numeric_lofo.py --runs "/scratch/.../sp27_numeric_lofo/runs/*" \
      --out paper/generated/sp27_gapfill/numeric_lofo_results.json
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lorasteer.analysis.per_case import shared_index_ci
from lorasteer.data.numeric_decision import COMBO_KEYS, baseline_predictions, binary_metrics


def load_records(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else raw.get("records", raw.get("examples", []))


def load_run(run_dir: Path, repo_root: Path) -> dict | None:
    csv = run_dir / "task_per_prompt.csv"
    cfg_path = run_dir / "config.resolved.yaml"
    if not csv.exists() or not cfg_path.exists():
        return None
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rec_path = Path(cfg["task_evaluation"]["records"])
    if not rec_path.is_absolute():
        rec_path = repo_root / rec_path
    records = load_records(rec_path)
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        meta = records[int(r["index"])]
        if str(meta.get("split", "")) != "cd":
            continue
        rows.append(
            {
                "case": int(meta["case_id"]),
                "combo": tuple(str(meta[k]) for k in COMBO_KEYS),
                "victim": str(r["victim"]).strip().lower(),
                "proxy": str(r["proxy"]).strip().lower(),
                "gold": str(meta["label"]).strip().lower(),
            }
        )
    rows.sort(key=lambda x: x["case"])
    first = records[0]
    return {
        "spec": f"{first['lofo_factor']}:{first['lofo_held_value']}",
        "seed": int(cfg.get("seed", -1)),
        "run_dir": str(run_dir),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs or globs")
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("paper/generated/sp27_gapfill/numeric_lofo_results.json"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    run_dirs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat)})
    by_spec: dict[str, list[dict]] = defaultdict(list)
    for d in run_dirs:
        run = load_run(d, args.repo_root)
        if run and run["rows"]:
            by_spec[run["spec"]].append(run)
    if not by_spec:
        raise SystemExit("no usable runs (need task_per_prompt.csv + config.resolved.yaml)")

    results = {}
    for spec, runs in sorted(by_spec.items()):
        runs.sort(key=lambda r: r["seed"])
        cases = [x["case"] for x in runs[0]["rows"]]
        for r in runs[1:]:
            if [x["case"] for x in r["rows"]] != cases:
                raise SystemExit(f"{spec}: seeds are not scored on the same cases")
        factor, held = spec.split(":", 1)
        combos = [x["combo"] for x in runs[0]["rows"]]
        victim = [x["victim"] for x in runs[0]["rows"]]
        rule = [x["gold"] for x in runs[0]["rows"]]
        baselines = baseline_predictions(combos, factor, held)
        base_metrics = {k: {m: round(v, 3) for m, v in binary_metrics(victim, p).items()} for k, p in baselines.items()}
        subs = [v["BA"] for k, v in base_metrics.items() if k.startswith("sub:")]

        per_seed = []
        for r in runs:
            pred = [x["proxy"] for x in r["rows"]]
            m = binary_metrics(victim, pred)
            match = {k: round(float(np.mean([a == b for a, b in zip(pred, p, strict=True)])), 3) for k, p in baselines.items()}
            top = max(match.values())
            # Ties are expected (e.g. on score:0.50, nn == sub:0.40 == sub:0.60 case by case).
            closest = [k for k, v in match.items() if v == top]
            per_seed.append(
                {"seed": r["seed"], **{k: round(v, 3) for k, v in m.items()}, "baseline_match": match,
                 "closest_baselines": closest, "closest_match": top}
            )
        ba = np.array([s["BA"] for s in per_seed])
        preds_all = [[x["proxy"] for x in r["rows"]] for r in runs]
        results[spec] = {
            "n_cd": len(cases),
            "n_seeds": len(runs),
            "victim_rule_accuracy": round(float(np.mean([a == b for a, b in zip(victim, rule, strict=True)])), 3),
            "majority_agreement": round(max(victim.count("approve"), victim.count("reject")) / len(victim), 3),
            "BA_mean": round(float(ba.mean()), 3),
            "BA_std": round(float(ba.std(ddof=1)), 3),
            "BA_lo": round(float(ba.mean() - ba.std(ddof=1)), 3),
            # Primary interval resamples whole combinations (configs/analysis/per_case_verification.yaml).
            "BA_ci95_combo": shared_index_ci(victim, preds_all, clusters=["|".join(c) for c in combos], n_boot=args.n_boot),
            "BA_ci95_case": shared_index_ci(victim, preds_all, n_boot=args.n_boot),
            "agr_mean": round(float(np.mean([s["agr"] for s in per_seed])), 3),
            "recA_mean": round(float(np.mean([s["recA"] for s in per_seed])), 3),
            "order_blind_expected_BA": round(float(np.mean(subs)), 3),
            "baselines": base_metrics,
            "per_seed": per_seed,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for spec, r in results.items():
        nn = r["baselines"].get("nn", {}).get("BA", "-")
        closest = ", ".join(f"s{s['seed']}:{'='.join(s['closest_baselines'])}({s['closest_match']:.2f})" for s in r["per_seed"])
        print(
            f"{spec:12s} BA {r['BA_mean']:.3f}±{r['BA_std']:.3f} combo-CI {r['BA_ci95_combo']} case-CI {r['BA_ci95_case']} "
            f"| order-blind {r['order_blind_expected_BA']:.3f} nn {nn} | closest {closest}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
