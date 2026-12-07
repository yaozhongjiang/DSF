#!/usr/bin/env python3
"""Aggregate S&P27 rerun outputs (one directory per suite) into mean/std tables."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

TOKEN_KEYS = ["top1", "top3_overlap", "top5_overlap", "top10_overlap", "raw_mse", "centered_mse", "kl",
              "entropy_gap", "score_norm_ratio", "top1_nll", "attack_seconds", "victim_calls"]
TASK_KEYS = ["pur", "pda", "agreement_proxy_victim", "agreement_base_victim", "delta_rec", "retention",
             "ppbr", "score_label_agreement", "score_proxy_label_accuracy", "score_victim_label_accuracy",
             "score_base_label_accuracy", "rouge_l", "exact_match", "refusal_agreement", "behavior_match"]
DEFENSE_KEYS = ["fpr", "false_positive_rate", "escalations", "low_information_fraction", "risk_max"]


def group_name(run_dir: str) -> str:
    return re.sub(r"-s\d+-[0-9a-f]{12}$", "", run_dir)


def stats(values: list[float]) -> dict[str, float] | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and v == v]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "n": len(vals)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out: dict[str, dict] = {}
    for suite in sorted(p for p in Path(args.root).iterdir() if p.is_dir() and p.name.startswith("sp27_")):
        groups: dict[str, list[Path]] = collections.defaultdict(list)
        for run in suite.iterdir():
            if (run / "metrics.json").exists():
                groups[group_name(run.name)].append(run)
        suite_out = {}
        for name, runs in sorted(groups.items()):
            m = [json.loads((r / "metrics.json").read_text()) for r in runs]
            t = [json.loads((r / "task_metrics.json").read_text()) for r in runs if (r / "task_metrics.json").exists()]
            th = [json.loads((r / "task_metrics_head_only.json").read_text()) for r in runs
                  if (r / "task_metrics_head_only.json").exists()]
            d = [json.loads((r / "defense_metrics.json").read_text()) for r in runs if (r / "defense_metrics.json").exists()]
            budgets = sorted({int(x.get("victim_calls", -1)) for x in m})
            entry = {"n_runs": len(runs), "n_done": sum((r / "DONE.json").exists() for r in runs), "victim_calls": budgets}
            for key in TOKEN_KEYS:
                s = stats([x.get(key) for x in m])
                if s:
                    entry[key] = s
            for prefix, rows in (("task_", t), ("task_head_", th)):
                for key in TASK_KEYS:
                    s = stats([x.get(key) for x in rows])
                    if s:
                        entry[prefix + key] = s
            for key in DEFENSE_KEYS:
                s = stats([x.get(key) for x in d])
                if s:
                    entry["defense_" + key] = s
            suite_out[name] = entry
        out[suite.name] = suite_out
    Path(args.output).write_text(json.dumps(out, indent=1))
    for suite, groups in out.items():
        print(f"== {suite}")
        for name, e in groups.items():
            fmt = lambda k: f"{e[k]['mean']:.3f}±{e[k]['std']:.3f}" if k in e else "-"
            extra = " ".join(f"{k[5:]}={fmt(k)}" for k in ("task_pur", "task_pda", "task_score_label_agreement") if k in e)
            print(f"  {name:42s} n={e['n_runs']} B={e['victim_calls']} T1={fmt('top1')} T10={fmt('top10_overlap')} "
                  f"MSE={fmt('raw_mse')} cMSE={fmt('centered_mse')} {extra}")


if __name__ == "__main__":
    main()
