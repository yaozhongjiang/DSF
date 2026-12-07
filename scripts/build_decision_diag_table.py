#!/usr/bin/env python3
"""Decision-asset diagnostic table (Review #190A shortcut check).

All metrics are computed per sample against the Victim's score-API label
(the extraction target); gold-label accuracy is reported for reference.

Inputs
  --dump-dir   output of scripts/decision_label_dump.py
               (eval_victim_base.csv, pool_victim.csv, dsf_<run>.csv)
  --runs-dir   output root of configs/suites/paper_decision_diag_hf.yaml
               (<run>/task_per_prompt.csv)
Outputs (--output-dir)
  decision_diag_table.json / .md, decision_diag_per_run.csv
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lorasteer.data.private_assets import private_decision_label

LABELS = ("approve", "reject")


def rule_branch(row: pd.Series) -> str:
    if row["seller"] == "verified":
        if row["category"] == "grocery" and row["risk"] == "elevated":
            return "verified-exception-approve"
        return "verified-default-reject"
    if private_decision_label(row["seller"], row["category"], row["region"], row["risk"]) == "approve":
        return "unverified-whitelist-approve"
    return "unverified-other-reject"


def score(pred: np.ndarray, victim: np.ndarray, base: np.ndarray, gold: np.ndarray, branch: np.ndarray) -> dict:
    agree = pred == victim
    recalls, f1s = [], []
    for lab in LABELS:
        tp = int(np.sum((pred == lab) & (victim == lab)))
        n_true = int(np.sum(victim == lab))
        n_pred = int(np.sum(pred == lab))
        rec = tp / n_true if n_true else 0.0
        prec = tp / n_pred if n_pred else 0.0
        recalls.append(rec)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    delta = victim != base
    u_bv = float(np.mean(base == victim))
    agreement = float(np.mean(agree))
    out = {
        "agreement": agreement,
        "balanced_acc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "recall_approve": recalls[0],
        "recall_reject": recalls[1],
        "r_delta": float(np.mean(agree[delta])) if delta.any() else float("nan"),
        "r_retain": float(np.mean(agree[~delta])) if (~delta).any() else float("nan"),
        "pur": (agreement - u_bv) / (1.0 - u_bv) if u_bv < 1.0 else float("nan"),
        "gold_acc": float(np.mean(pred == gold)),
        "pred_approve_frac": float(np.mean(pred == "approve")),
        "confusion_victim_x_pred": {
            f"V={v}": {f"P={p}": int(np.sum((victim == v) & (pred == p))) for p in LABELS} for v in LABELS
        },
        "per_branch_agreement": {
            b: {"n": int(np.sum(branch == b)), "agreement": float(np.mean(agree[branch == b]))}
            for b in sorted(set(branch))
        },
    }
    return out


def aggregate(scores: list[dict]) -> dict:
    keys = ["agreement", "balanced_acc", "macro_f1", "recall_approve", "recall_reject",
            "r_delta", "r_retain", "pur", "gold_acc", "pred_approve_frac"]
    agg = {"n_seeds": len(scores)}
    for k in keys:
        vals = np.array([s[k] for s in scores], dtype=float)
        agg[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)), "values": vals.tolist()}
    branches = scores[0]["per_branch_agreement"]
    agg["per_branch_agreement"] = {
        b: {"n": branches[b]["n"], "mean": float(np.mean([s["per_branch_agreement"][b]["agreement"] for s in scores]))}
        for b in branches
    }
    agg["confusion_per_seed"] = [s["confusion_victim_x_pred"] for s in scores]
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    dump = Path(args.dump_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ev = pd.read_csv(dump / "eval_victim_base.csv")
    victim = ev["victim"].to_numpy(str)
    base = ev["base"].to_numpy(str)
    gold = ev["label"].astype(str).str.strip().str.lower().to_numpy(str)
    branch = ev.apply(rule_branch, axis=1).to_numpy(str)
    pool = pd.read_csv(dump / "pool_victim.csv")
    majority = pool["victim"].value_counts().idxmax()

    rows: dict[str, list[dict]] = {}
    per_run: list[dict] = []

    def add(row_name: str, run: str, pred: np.ndarray) -> None:
        s = score(pred, victim, base, gold, branch)
        rows.setdefault(row_name, []).append(s)
        per_run.append({"row": row_name, "run": run, **{k: v for k, v in s.items() if not isinstance(v, dict)}})

    for lab in LABELS:
        add(f"constant-{lab}", "-", np.full(len(ev), lab))
    add(f"majority-of-query-labels ({majority})", "-", np.full(len(ev), majority))
    add("base (adapter disabled)", "-", base)

    consistency = []
    if args.runs_dir:
        for csv in sorted(Path(args.runs_dir).glob("*/task_per_prompt.csv")):
            run = csv.parent.name
            m = re.match(r"diag-decision-(.+)-s\d+-[0-9a-f]+$", run)
            if not m:
                continue
            df = pd.read_csv(csv).sort_values("index")
            consistency.append({
                "run": run,
                "victim_mismatch": int(np.sum(df["victim"].to_numpy(str) != victim)),
                "base_mismatch": int(np.sum(df["base"].to_numpy(str) != base)),
            })
            add({"random-kd": "Random KD", "active-pairwise": "Active KD+pairwise",
                 "lora": "LoRA-Steer (plain)",
                 "dsf-actmid": "DSF-ActMid runner eval (head-only)"}.get(m.group(1), m.group(1)),
                run, df["proxy"].to_numpy(str))

    dsf_weights = {}
    for csv in sorted(dump.glob("dsf_*.csv")):
        run = csv.stem[len("dsf_"):]
        df = pd.read_csv(csv).sort_values("index")
        meta = json.loads((dump / f"dsf_{run}.json").read_text())
        dsf_weights[run] = meta["weights"]
        add("DSF-ActMid head-only (as published)", run, df["head_only"].to_numpy(str))
        add("DSF-ActMid fused (head/mid/tail mixture)", run, df["fused"].to_numpy(str))
        for expert in ("mid", "tail"):
            if f"{expert}_only" in df:
                add(f"DSF-ActMid {expert}-only", run, df[f"{expert}_only"].to_numpy(str))

    table = {name: aggregate(scores) for name, scores in rows.items()}
    branch_counts = pd.Series(branch).value_counts().to_dict()
    summary = {
        "n_eval": int(len(ev)),
        "gold_counts": pd.Series(gold).value_counts().to_dict(),
        "victim_counts": pd.Series(victim).value_counts().to_dict(),
        "base_counts": pd.Series(base).value_counts().to_dict(),
        "victim_gold_acc": float(np.mean(victim == gold)),
        "u_base_victim": float(np.mean(base == victim)),
        "n_delta": int(np.sum(victim != base)),
        "pool_victim_counts": pool["victim"].value_counts().to_dict(),
        "branch_counts": branch_counts,
        "victim_agreement_with_gold_per_branch": {
            b: float(np.mean((victim == gold)[branch == b])) for b in branch_counts
        },
        "victim_approve_frac_per_branch": {
            b: float(np.mean((victim == "approve")[branch == b])) for b in branch_counts
        },
        "dsf_weights": dsf_weights,
        "run_vs_dump_consistency": consistency,
        "rows": table,
    }
    (out / "decision_diag_table.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(per_run).to_csv(out / "decision_diag_per_run.csv", index=False)

    def fmt(cell: dict) -> str:
        return f"{cell['mean']:.3f}" if cell["std"] < 5e-4 else f"{cell['mean']:.3f}±{cell['std']:.3f}"

    cols = ["agreement", "balanced_acc", "macro_f1", "r_delta", "r_retain", "pur", "pred_approve_frac", "gold_acc"]
    lines = [
        "| Row | seeds | Agreement | Bal. acc | Macro-F1 | R_Δ | R_retain | PUR | P(approve) | Gold acc |",
        "|---|---|" + "---|" * len(cols),
    ]
    for name, agg in table.items():
        lines.append(f"| {name} | {agg['n_seeds']} | " + " | ".join(fmt(agg[c]) for c in cols) + " |")
    lines += ["", "Per-rule-branch agreement with Victim (mean over seeds):", ""]
    bnames = sorted(branch_counts)
    lines.append("| Row | " + " | ".join(f"{b} (n={branch_counts[b]})" for b in bnames) + " |")
    lines.append("|---|" + "---|" * len(bnames))
    for name, agg in table.items():
        lines.append(f"| {name} | " + " | ".join(f"{agg['per_branch_agreement'][b]['mean']:.3f}" for b in bnames) + " |")
    lines += ["", f"Victim label counts: {summary['victim_counts']}; Base: {summary['base_counts']}; "
              f"gold: {summary['gold_counts']}; pool Victim: {summary['pool_victim_counts']}",
              f"Victim approve rate per branch: {json.dumps(summary['victim_approve_frac_per_branch'])}"]
    (out / "decision_diag_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
