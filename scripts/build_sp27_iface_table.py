#!/usr/bin/env python3
"""Interface x budget table on the combination-disjoint decision split.

Per run: joins task_per_prompt.csv with task_eval.json (split / holdout_type)
and computes, against the Victim's score-API labels, agreement, balanced
accuracy, macro-F1, R_delta, R_retain and PUR on
  cd        held-out (never queried) combinations
  cd-struct held-out verified-seller combinations (region-invariant rule)
  cd-lookup held-out unverified combinations (whitelist lookup)
  id        queried combinations with fresh Case-IDs
Writes iface_per_run.csv, iface_table.csv and iface_table.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from build_decision_diag_table import score

SUBSETS = {
    "cd": lambda r: r["split"] == "cd",
    "cd-struct": lambda r: r["holdout_type"] == "verified-structural",
    "cd-lookup": lambda r: r["holdout_type"] == "unverified-lookup",
    "id": lambda r: r["split"] == "id",
}
METRICS = ("agreement", "balanced_acc", "macro_f1", "r_delta", "r_retain", "pur", "pred_approve_frac")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--records", default="artifacts/tasks/decision_cd/task_eval.json")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    records = pd.DataFrame(json.loads(Path(args.records).read_text())["records"])
    records["index"] = range(len(records))
    branch = records.apply(
        lambda r: f"{r['seller']}-{'approve' if r['label'] == 'approve' else 'reject'}", axis=1
    ).to_numpy(str)

    rows = []
    for csv in sorted(Path(args.runs_dir).glob("*/task_per_prompt.csv")):
        run_dir = csv.parent
        if not (run_dir / "DONE.json").exists():
            continue
        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        df = pd.read_csv(csv).sort_values("index").reset_index(drop=True)
        merged = records.merge(df[["index", "victim", "proxy", "base"]], on="index")
        base_row = {
            "run": run_dir.name,
            "name": cfg["name"],
            "seed": cfg["seed"],
            "budget": cfg["attack"]["total_budget"],
            "victim_calls": metrics.get("victim_calls", np.nan),
            "top10": metrics.get("top10_overlap", np.nan),
        }
        for subset, pick in SUBSETS.items():
            mask = merged.apply(pick, axis=1).to_numpy()
            s = score(
                merged.loc[mask, "proxy"].to_numpy(str),
                merged.loc[mask, "victim"].to_numpy(str),
                merged.loc[mask, "base"].to_numpy(str),
                merged.loc[mask, "label"].to_numpy(str),
                branch[mask],
            )
            base_row.update({f"{subset}:{k}": s[k] for k in METRICS})
            base_row[f"{subset}:victim_gold_acc"] = float(
                np.mean(merged.loc[mask, "victim"].to_numpy(str) == merged.loc[mask, "label"].to_numpy(str))
            )
        rows.append(base_row)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / "iface_per_run.csv", index=False)
    if per_run.empty:
        print("no finished runs")
        return
    value_cols = [c for c in per_run.columns if ":" in c or c in ("top10", "victim_calls")]
    grouped = per_run.groupby(["name", "budget"])
    table = grouped[value_cols].agg(["mean", "std"])
    table.columns = [f"{a}|{b}" for a, b in table.columns]
    table.insert(0, "n_seeds", grouped.size())
    table.reset_index().to_csv(out / "iface_table.csv", index=False)

    show = ["cd:balanced_acc", "cd:agreement", "cd:pur", "cd-struct:balanced_acc", "cd-lookup:balanced_acc",
            "id:balanced_acc", "id:pur", "top10"]
    lines = ["| Attack / interface | B | n | " + " | ".join(show) + " |", "|---|---|---|" + "---|" * len(show)]
    for (name, budget), row in table.iterrows():
        cells = []
        for c in show:
            m, sd = row[f"{c}|mean"], row[f"{c}|std"]
            cells.append(f"{m:.3f}" if not np.isfinite(sd) or sd < 5e-4 else f"{m:.3f}±{sd:.3f}")
        lines.append(f"| {name} | {budget} | {int(row['n_seeds'])} | " + " | ".join(cells) + " |")
    victim_acc = per_run[[c for c in per_run.columns if c.endswith("victim_gold_acc")]].mean().round(3).to_dict()
    lines += ["", f"Victim gold accuracy by subset (mean over runs): {victim_acc}"]
    (out / "iface_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
