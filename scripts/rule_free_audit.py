#!/usr/bin/env python3
"""Rule-free audit: value-substitution baselines from endpoint queries only.

Section "Auditing Without the Rule" of the paper claims that the substitution
baseline needs no private rule: for a held-out case x and a seen value w, its
prediction is the endpoint's own answer to x with the hidden value replaced by w.
This script does exactly that and checks that the case-by-case verdicts match the
rule-derived ones.

Two phases.

  query    (GPU) For every held-out record (split=cd) of the given LOFO split
           directories and every seen value w of its held factor, rewrite the
           factor line of the prompt to w, deduplicate, and ask the victim for its
           label through the same score-API path the attacks use. Writes a cache
           {sha1(prompt): label} plus the number of endpoint calls.
           --oracle rule labels the counterfactuals with the private rule instead
           of a model (CPU; for testing the pipeline only).

  analyze  (CPU) For every run group of the per-case manifest, rebuild the
           sub:<w> baselines from the cache, and classify each run (single /
           per-combination / none, theta from the manifest) twice: with the
           endpoint-derived baselines and with the rule-derived ones. Reports
           per-case agreement of the two baselines, verdict concordance, and the
           endpoint calls an auditor needed.

Usage (cluster repo root, PYTHONPATH=src):
  python scripts/rule_free_audit.py query --model NousResearch/Llama-2-7b-hf \
      --victim-adapter artifacts/victims/decision \
      --splits "artifacts/tasks/decision_lofo/lofo_*" --cache results/rule_free/llama_decision.json
  python scripts/rule_free_audit.py analyze --cache results/rule_free/llama_decision.json \
      --groups llama_b3_full llama_region_qseed --out results/rule_free/audit_llama.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import yaml

from lorasteer.data import numeric_decision as nd
from lorasteer.data.private_assets import CATEGORY, REGION, RISK, SELLER, private_decision_label
from lorasteer.data.task_io import load_task_records

# Prompt line that carries each factor, for both decision assets.
LINE = {"seller": "Seller", "category": "Category", "region": "Region", "risk": "Risk signal", "score": "Risk score"}
ASSETS = {
    "private_decision": {"keys": ("seller", "category", "region", "risk"),
                         "domains": {"seller": SELLER, "category": CATEGORY, "region": REGION, "risk": RISK},
                         "label": private_decision_label},
    "private_decision_numeric": {"keys": nd.COMBO_KEYS, "domains": nd.FACTORS, "label": nd.numeric_decision_label},
}


def sha(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def asset_of(record: dict) -> str:
    return "private_decision_numeric" if "score" in record else "private_decision"


def counterfactual(prompt: str, factor: str, held: str, w: str) -> str:
    pat = re.compile(rf"^({re.escape(LINE[factor])}:\s*){re.escape(held)}\s*$", re.M)
    new, n = pat.subn(rf"\g<1>{w}", prompt)
    if n != 1:
        raise ValueError(f"expected one '{LINE[factor]}: {held}' line, found {n}")
    return new


def held_records(split_dir: Path) -> list[dict]:
    recs = load_task_records(split_dir / "task_eval.json")
    return [r for r in recs if str(r.get("split")) == "cd"]


def factor_held(rec: dict, split_dir: Path | None = None) -> tuple[str, str]:
    if rec.get("lofo_factor"):
        return str(rec["lofo_factor"]), str(rec["lofo_held_value"])
    ht = str(rec.get("holdout_type", ""))          # categorical splits: "lofo-<factor>-<value>"
    m = re.match(r"lofo-([a-z]+)-(.+)$", ht)
    if not m:
        raise ValueError(f"cannot read the held factor of record {rec.get('case_id')}")
    return m.group(1), m.group(2)


def cmd_query(args) -> None:
    dirs = sorted(Path(p) for p in glob.glob(args.splits))
    if not dirs:
        raise SystemExit(f"no split directories match {args.splits}")
    todo: dict[str, dict] = {}
    n_held = 0
    for d in dirs:
        for r in held_records(d):
            n_held += 1
            factor, held = factor_held(r)
            asset = ASSETS[asset_of(r)]
            for w in asset["domains"][factor]:
                if w == held:
                    continue
                p = counterfactual(r["prompt"], factor, held, w)
                combo = [str(r[k]) for k in asset["keys"]]
                combo[asset["keys"].index(factor)] = w
                todo.setdefault(sha(p), {"prompt": p, "label": asset["label"](*combo)})
    items = list(todo.items())
    if args.oracle == "rule":
        answers = [v["label"] for _, v in items]
    else:
        from lorasteer.evaluation.task_runner import _batch_label_preds, _label_token_ids
        from lorasteer.models.factory import build_backend
        victim = build_backend({
            "backend": "hf", "model_name_or_path": args.model, "device": args.device, "dtype": "float16",
            "rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
            "trainable": False, "adapter_path": args.victim_adapter, "randomize_adapter": False,
            "max_length": 384})
        label_ids = _label_token_ids(victim.tokenizer, ["approve", "reject"])
        if label_ids is None:
            raise SystemExit("label tokens do not map for this tokenizer")
        answers = _batch_label_preds(victim, [v["prompt"] for _, v in items], label_ids, args.batch_size)
    cache = {k: str(a).strip().lower() for (k, _), a in zip(items, answers)}
    agree = sum(cache[k] == v["label"] for k, v in items) / max(1, len(items))
    out = {"model": args.model, "victim_adapter": args.victim_adapter, "oracle": args.oracle,
           "splits": [str(d) for d in dirs], "n_held_cases": n_held, "n_calls": len(items),
           "endpoint_rule_agreement": agree, "labels": cache}
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.cache.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "labels"}, indent=2))


def verdict(preds: list[str], subs: dict[str, list[str]], combos: list[str], theta: float) -> dict:
    match = {w: sum(a == b for a, b in zip(preds, sp)) / len(preds) for w, sp in subs.items()}
    by = defaultdict(list)
    for i, c in enumerate(combos):
        by[c].append(i)
    cell = sum(max(sum(preds[i] == subs[w][i] for i in idx) for w in subs) for idx in by.values()) / len(preds)
    best = max(match, key=match.get)
    v = "single" if match[best] >= theta else ("per-combination" if cell >= theta else "none")
    return {"verdict": v, "best": best, "best_match": round(match[best], 4), "cell_match": round(cell, 4)}


def cmd_analyze(args) -> None:
    from lorasteer.analysis.per_case import load_run
    cache_obj = json.loads(args.cache.read_text())
    cache = cache_obj["labels"]
    man = yaml.safe_load(args.manifest.read_text())
    theta = float(man["thresholds"]["single_substitution_min_match"])
    report = {"cache": str(args.cache), "n_calls": cache_obj["n_calls"],
              "endpoint_rule_agreement_all_calls": cache_obj["endpoint_rule_agreement"], "groups": {}}
    for g in args.groups:
        pattern = os.path.expandvars(man["lofo_groups"][g]["runs"])
        runs = [r for r in (load_run(d, args.repo_root) for d in sorted(glob.glob(pattern))) if r is not None]
        rows_out, missing = [], 0
        for run in runs:
            recs = load_task_records(run.records_path)
            held = [r for r in run.rows if str(r.get("split")) == "cd"]
            if not held:
                continue
            first = recs[held[0]["index"]]
            factor, hv = factor_held(first)
            asset = ASSETS[asset_of(first)]
            preds = [r["proxy"] for r in held]
            combos = ["|".join(str(r[k]) for k in asset["keys"]) for r in held]
            ep, rule = {}, {}
            for w in asset["domains"][factor]:
                if w == hv:
                    continue
                e_col, r_col = [], []
                for r in held:
                    key = sha(counterfactual(recs[r["index"]]["prompt"], factor, hv, w))
                    if key not in cache:
                        missing += 1
                    e_col.append(cache.get(key, "?"))
                    combo = [str(r[k]) for k in asset["keys"]]
                    combo[asset["keys"].index(factor)] = w
                    r_col.append(asset["label"](*combo))
                ep[w], rule[w] = e_col, r_col
            base_agree = sum(a == b for w in ep for a, b in zip(ep[w], rule[w])) / sum(len(v) for v in ep.values())
            ve, vr = verdict(preds, ep, combos, theta), verdict(preds, rule, combos, theta)
            rows_out.append({"run": run.name, "seed": run.seed, "spec": f"{factor}:{hv}", "n_held": len(held),
                             "baseline_agreement": round(base_agree, 4), "endpoint": ve, "rule": vr,
                             "concordant": ve["verdict"] == vr["verdict"] and ve["best"] == vr["best"]})
        report["groups"][g] = {
            "runs": len(rows_out), "missing_cache_entries": missing,
            "concordant": sum(r["concordant"] for r in rows_out),
            "min_baseline_agreement": min((r["baseline_agreement"] for r in rows_out), default=None),
            "endpoint_substitutions": sum(r["endpoint"]["verdict"] != "none" for r in rows_out),
            "rule_substitutions": sum(r["rule"]["verdict"] != "none" for r in rows_out),
            "per_run": rows_out}
        print(f"{g}: {len(rows_out)} runs, concordant {report['groups'][g]['concordant']}, "
              f"substitutions endpoint/rule {report['groups'][g]['endpoint_substitutions']}/"
              f"{report['groups'][g]['rule_substitutions']}, min baseline agreement "
              f"{report['groups'][g]['min_baseline_agreement']}, missing {missing}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("--splits", required=True, help="glob of LOFO split directories (task_eval.json inside)")
    q.add_argument("--cache", type=Path, required=True)
    q.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    q.add_argument("--victim-adapter", default="artifacts/victims/decision")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--batch-size", type=int, default=8)
    q.add_argument("--oracle", choices=("model", "rule"), default="model")
    a = sub.add_parser("analyze")
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--groups", nargs="+", required=True)
    a.add_argument("--manifest", type=Path, default=Path("configs/analysis/per_case_verification.yaml"))
    a.add_argument("--repo-root", default=".")
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"query": cmd_query, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
