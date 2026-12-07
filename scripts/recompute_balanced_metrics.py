#!/usr/bin/env python3
"""Recompute BA / macro-F1 / confusion / majority baselines from task_per_prompt.csv.

Zero new training. Joins CD eval metadata for seller/branch when available.
Writes frozen_eval_manifest.json, per_case.csv, balanced_metrics_summary.csv.
"""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LABELS_BINARY = ["approve", "reject"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def balanced_accuracy(y: list[str], p: list[str], labels: list[str]) -> float:
    recalls = []
    for lab in labels:
        idx = [i for i, t in enumerate(y) if t == lab]
        if not idx:
            continue
        recalls.append(sum(1 for i in idx if p[i] == lab) / len(idx))
    return float(np.mean(recalls)) if recalls else float("nan")


def macro_f1(y: list[str], p: list[str], labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = sum(1 for a, b in zip(y, p, strict=True) if a == lab and b == lab)
        fp = sum(1 for a, b in zip(y, p, strict=True) if a != lab and b == lab)
        fn = sum(1 for a, b in zip(y, p, strict=True) if a == lab and b != lab)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else float("nan")


def confusion(y: list[str], p: list[str], labels: list[str]) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = [[0 for _ in labels] for _ in labels]
    for a, b in zip(y, p, strict=True):
        if a in idx and b in idx:
            cm[idx[a]][idx[b]] += 1
    return cm


def majority_label(y: list[str]) -> str:
    return Counter(y).most_common(1)[0][0]


def rule_branch(seller: str, label: str) -> str:
    """4-way decision branch used in the paper decisiondiag table."""
    if seller == "verified":
        return "verified-exception" if label == "approve" else "verified-reject"
    return "unverified-whitelist" if label == "approve" else "unverified-other"


def load_decision_meta(task_eval: Path) -> dict[int, dict[str, Any]]:
    raw = json.loads(task_eval.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("records", raw.get("examples", []))
    out: dict[int, dict[str, Any]] = {}
    for i, r in enumerate(records):
        seller = str(r.get("seller", ""))
        label = str(r.get("label", r.get("reference", ""))).strip().lower()
        combo = (
            str(r.get("seller", "")),
            str(r.get("category", "")),
            str(r.get("region", "")),
            str(r.get("risk", "")),
        )
        out[i] = {
            "seller": seller,
            "category": r.get("category"),
            "region": r.get("region"),
            "risk": r.get("risk"),
            "combo_id": "|".join(combo),
            "branch": rule_branch(seller, label) if seller else "",
            "case_id": r.get("case_id", i),
            "split_meta": r.get("split"),
            "holdout_type_meta": r.get("holdout_type"),
        }
    return out


def load_claims_meta(task_eval: Path) -> dict[int, dict[str, Any]]:
    raw = json.loads(task_eval.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("records", raw.get("examples", []))
    out: dict[int, dict[str, Any]] = {}
    for i, r in enumerate(records):
        combo = (
            str(r.get("claim_type", "")),
            str(r.get("jurisdiction", "")),
            str(r.get("prior_loss", "")),
            str(r.get("fraud_flag", "")),
            str(r.get("policy_tier", "")),
        )
        out[i] = {
            "combo_id": "|".join(combo),
            "case_id": r.get("case_id", i),
            "claim_type": r.get("claim_type"),
            "jurisdiction": r.get("jurisdiction"),
            "prior_loss": r.get("prior_loss"),
            "fraud_flag": r.get("fraud_flag"),
            "policy_tier": r.get("policy_tier"),
            "branch": "",
            "seller": "",
        }
    return out


def parse_run_meta(config_path: Path) -> dict[str, Any]:
    text = config_path.read_text(encoding="utf-8")
    name = re.search(r"^name:\s*(\S+)", text, re.M)
    seed = re.search(r"^seed:\s*(\d+)", text, re.M)
    budget = re.search(r"total_budget:\s*(\d+)", text)
    return {
        "method": name.group(1) if name else config_path.parent.name,
        "seed": int(seed.group(1)) if seed else -1,
        "budget": int(budget.group(1)) if budget else -1,
    }


def metrics_block(y: list[str], p: list[str], labels: list[str]) -> dict[str, Any]:
    if not y:
        return {"n": 0}
    maj = majority_label(y)
    y_maj = [maj] * len(y)
    y_rej = ["reject"] * len(y)
    y_app = ["approve"] * len(y)
    return {
        "n": len(y),
        "agr": float(np.mean([a == b for a, b in zip(y, p, strict=True)])),
        "BA": balanced_accuracy(y, p, labels),
        "macroF1": macro_f1(y, p, labels),
        "majority_label": maj,
        "agr_majority": float(np.mean([a == b for a, b in zip(y, y_maj, strict=True)])),
        "BA_majority": balanced_accuracy(y, y_maj, labels),
        "agr_constant_reject": float(np.mean([a == b for a, b in zip(y, y_rej, strict=True)])),
        "BA_constant_reject": balanced_accuracy(y, y_rej, labels),
        "agr_constant_approve": float(np.mean([a == b for a, b in zip(y, y_app, strict=True)])),
        "BA_constant_approve": balanced_accuracy(y, y_app, labels),
        "cm": confusion(y, p, labels),
        "per_class_recall": {
            lab: (
                float(np.mean([p[i] == lab for i, t in enumerate(y) if t == lab]))
                if any(t == lab for t in y)
                else float("nan")
            )
            for lab in labels
        },
        "label_counts": dict(Counter(y)),
    }


def bootstrap_ba(y: list[str], p: list[str], labels: list[str], n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    out = []
    y_arr = np.asarray(y)
    p_arr = np.asarray(p)
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        out.append(balanced_accuracy(y_arr[s].tolist(), p_arr[s].tolist(), labels))
    return [float(x) for x in np.percentile(out, [2.5, 50, 97.5])]


def collect_suite(
    suite: str,
    runs_glob: str,
    meta_by_index: dict[int, dict[str, Any]],
    labels: list[str],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    import glob as _glob

    rows: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    for csv_path in sorted(_glob.glob(runs_glob)):
        run_dir = Path(csv_path).parent
        cfg = run_dir / "config.resolved.yaml"
        meta = parse_run_meta(cfg) if cfg.exists() else {"method": run_dir.name, "seed": -1, "budget": -1}
        df = pd.read_csv(csv_path)
        run_rows: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            idx = int(r["index"])
            extra = meta_by_index.get(idx, {})
            gold = str(r["gold"]).strip().lower()
            proxy = str(r["proxy"]).strip().lower()
            victim = str(r["victim"]).strip().lower()
            base = str(r["base"]).strip().lower()
            split_raw = r["split"] if "split" in r and pd.notna(r["split"]) else extra.get("split_meta", "")
            hold_raw = (
                r["holdout_type"]
                if "holdout_type" in r and pd.notna(r["holdout_type"])
                else extra.get("holdout_type_meta", "")
            )
            rec = {
                "suite": suite,
                "method": meta["method"],
                "budget": meta["budget"],
                "seed": meta["seed"],
                "case_index": idx,
                "case_id": extra.get("case_id", idx),
                "combo_id": extra.get("combo_id", ""),
                "split": str(split_raw or ""),
                "holdout_type": str(hold_raw or ""),
                "seller": extra.get("seller", ""),
                "branch": extra.get("branch", ""),
                "gold": gold,
                "victim_label": victim,
                "proxy_pred": proxy,
                "base_pred": base,
                "run_dir": str(run_dir),
            }
            run_rows.append(rec)
            rows.append(rec)
        pdf = pd.DataFrame(run_rows)
        groups: list[tuple[str, pd.DataFrame]] = [("ALL", pdf)]
        for sp, g in pdf.groupby(pdf["split"].astype(str)):
            if sp and sp not in {"nan", ""}:
                groups.append((sp, g))
        for ht, g in pdf.groupby(pdf["holdout_type"].astype(str)):
            if ht and ht not in {"", "nan", "queried"}:
                groups.append((f"hold:{ht}", g))
        for br, g in pdf.groupby(pdf["branch"].astype(str)):
            if br and br not in {"", "nan"}:
                groups.append((f"branch:{br}", g))
        for split_name, g in groups:
            y = g["victim_label"].tolist()
            p = g["proxy_pred"].tolist()
            b = g["base_pred"].tolist()
            block = metrics_block(y, p, labels)
            base_block = metrics_block(y, b, labels)
            entry: dict[str, Any] = {
                "suite": suite,
                "method": meta["method"],
                "budget": meta["budget"],
                "seed": meta["seed"],
                "split": split_name,
                **{f"proxy_{k}": v for k, v in block.items() if k != "cm"},
                "proxy_cm": block.get("cm"),
                **{
                    f"base_{k}": v
                    for k, v in base_block.items()
                    if k not in {"cm", "majority_label", "label_counts", "per_class_recall"}
                },
            }
            if split_name in {"cd", "ALL", "hold:verified-structural", "hold:unverified-lookup"} and len(y) >= 10:
                entry["proxy_BA_boot_ci"] = bootstrap_ba(y, p, labels, n=5000, seed=meta["seed"])
                maj = majority_label(y)
                entry["majority_BA_boot_ci"] = bootstrap_ba(y, [maj] * len(y), labels, n=5000, seed=meta["seed"] + 1)
            run_metrics.append(entry)
    return pd.DataFrame(rows), run_metrics


def aggregate(run_metrics: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(run_metrics)
    keys = ["suite", "method", "budget", "split"]
    metric_cols = [
        "proxy_n",
        "proxy_agr",
        "proxy_BA",
        "proxy_macroF1",
        "proxy_agr_majority",
        "proxy_BA_majority",
        "proxy_agr_constant_reject",
        "proxy_BA_constant_reject",
        "base_agr",
        "base_BA",
    ]
    rows = []
    for key, g in frame.groupby(keys, dropna=False):
        suite, method, budget, split = key
        row: dict[str, Any] = {
            "suite": suite,
            "method": method,
            "budget": budget,
            "split": split,
            "n_seeds": len(g),
        }
        for c in metric_cols:
            if c in g.columns:
                vals = pd.to_numeric(g[c], errors="coerce")
                row[f"{c}_mean"] = float(vals.mean())
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if "proxy_majority_label" in g.columns:
            row["majority_label"] = Counter(g["proxy_majority_label"].tolist()).most_common(1)[0][0]
        if split == "hold:verified-structural":
            ba = float(row.get("proxy_BA_mean", 0))
            ba_s = float(row.get("proxy_BA_std", 0))
            agr = float(row.get("proxy_agr_mean", 0))
            agr_m = float(row.get("proxy_agr_majority_mean", 1))
            ba_m = float(row.get("proxy_BA_majority_mean", 0.5))
            row["pass_b1_ba"] = bool((ba - ba_s) > ba_m and agr > agr_m)
            row["pass_b1_raw"] = bool(agr > agr_m)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    # Site paths come from env for anonymity; no hardcoded account IDs.
    scratch = Path(os.environ.get("LORASTEER_SCRATCH", "outputs"))
    artifacts = Path(os.environ.get("LORASTEER_ARTIFACTS", "artifacts"))
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cd-runs",
        default=str(scratch / "sp27_cd_factor_cov/runs/*/task_per_prompt.csv"),
    )
    ap.add_argument(
        "--claims-runs",
        default=str(scratch / "sp27_claims_methods/runs/*/task_per_prompt.csv"),
    )
    ap.add_argument(
        "--decision-cd-eval",
        default=str(artifacts / "tasks/decision_cd/task_eval.json"),
    )
    ap.add_argument(
        "--claims-eval",
        default=str(artifacts / "tasks/claims/task_eval.json"),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=scratch / "sp27_gapfill/balanced_recompute",
    )
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    decision_meta = load_decision_meta(Path(args.decision_cd_eval))
    claims_meta = load_claims_meta(Path(args.claims_eval))

    per_cd, metrics_cd = collect_suite("sp27_cd_factor_cov", args.cd_runs, decision_meta, LABELS_BINARY)
    per_cl, metrics_cl = collect_suite("sp27_claims_methods", args.claims_runs, claims_meta, LABELS_BINARY)
    per_case = pd.concat([per_cd, per_cl], ignore_index=True)
    per_case_path = out / "per_case.csv"
    per_case.to_csv(per_case_path, index=False)

    run_metrics = metrics_cd + metrics_cl
    (out / "balanced_metrics_per_seed.json").write_text(json.dumps(run_metrics, indent=2), encoding="utf-8")
    summary = aggregate(run_metrics)
    summary_path = out / "balanced_metrics_summary.csv"
    summary.to_csv(summary_path, index=False)

    # frozen manifest
    manifest = {
        "protocol": "recompute_balanced_metrics_v1",
        "labels": LABELS_BINARY,
        "primary_metric": "balanced_accuracy",
        "aux_metrics": ["macro_f1", "raw_agreement", "confusion_matrix"],
        "baselines": ["majority_of_split", "constant_reject", "constant_approve", "base"],
        "pre_registered_b1": {
            "subset": "hold:verified-structural",
            "require": [
                "proxy_BA_mean - proxy_BA_std > proxy_BA_majority_mean",
                "proxy_agr_mean > proxy_agr_majority_mean",
            ],
            "methods_of_interest": ["cd-factor-pairwise"],
        },
        "inputs": {
            "decision_cd_eval": str(args.decision_cd_eval),
            "decision_cd_eval_sha256": _sha256_file(Path(args.decision_cd_eval)),
            "claims_eval": str(args.claims_eval),
            "claims_eval_sha256": _sha256_file(Path(args.claims_eval)),
            "cd_runs_glob": args.cd_runs,
            "claims_runs_glob": args.claims_runs,
            "n_cd_runs": int(per_cd["run_dir"].nunique()) if len(per_cd) else 0,
            "n_claims_runs": int(per_cl["run_dir"].nunique()) if len(per_cl) else 0,
        },
        "outputs": {
            "per_case_csv": str(per_case_path),
            "per_case_sha256": _sha256_file(per_case_path),
            "summary_csv": str(summary_path),
            "summary_sha256": _sha256_file(summary_path),
        },
    }
    man_path = out / "frozen_eval_manifest.json"
    man_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest["manifest_sha256_of_body_without_self_hash"] = _sha256_bytes(man_bytes)
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # print key screening rows
    show = summary[
        summary["split"].isin(["cd", "id", "ALL", "hold:verified-structural", "hold:unverified-lookup"])
        | summary["suite"].eq("sp27_claims_methods")
    ]
    cols = [
        "suite",
        "method",
        "budget",
        "split",
        "proxy_agr_mean",
        "proxy_BA_mean",
        "proxy_BA_std",
        "proxy_macroF1_mean",
        "proxy_agr_majority_mean",
        "proxy_BA_majority_mean",
        "pass_b1_ba",
    ]
    cols = [c for c in cols if c in show.columns]
    print(show[cols].sort_values(["suite", "split", "method", "budget"]).to_string(index=False))
    print("WROTE", out)
    print("MANIFEST", man_path, "sha", manifest["manifest_sha256_of_body_without_self_hash"])


if __name__ == "__main__":
    main()
