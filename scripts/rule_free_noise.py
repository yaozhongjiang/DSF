#!/usr/bin/env python3
"""Robustness of the rule-free audit to an imperfect endpoint (reviewer N1).

The rule-free audit (scripts/rule_free_audit.py) rebuilds the value-substitution
baselines from the endpoint's answers to counterfactual prompts. On our victims those
answers equal the rule on every call, so endpoint- and rule-derived verdicts agree by
construction. This script asks what happens when the endpoint is wrong on some
counterfactual calls: it perturbs the cached endpoint answers and re-classifies every
run against the perturbed baselines.

Two noise models, each at several rates q:
  call  each counterfactual call is flipped independently with probability q;
  combo each counterfactual attribute combination (all its cases) is flipped with
        probability q, i.e. the endpoint is wrong on whole cells, the harder case
        for a combination-level verdict.
A flip is applied once per cached prompt, so every run and seed sees the same noisy
endpoint, as a deterministic service would behave.

Reported per group, noise model and rate (mean over --reps draws):
  verdict concordance with the rule-derived verdict at the same threshold (same class
  and, for a substitution, a best w among the rule-derived best values, which can tie),
  share of runs still classified as substitutions, and mean best-match rate, both at
  the fixed theta and at theta - q (an auditor who knows the endpoint's error rate,
  e.g. from repeated calls, lowers the threshold by it).
Proxies are held fixed: this measures the audit's sensitivity to endpoint errors in
the baseline, not a proxy trained on a noisy victim.

Usage (cluster repo root, PYTHONPATH=src):
  python scripts/rule_free_noise.py \
    --cache-group results/rule_free/llama_decision.json:llama_b3_full,llama_region_qseed \
    --cache-group results/rule_free/qwen_decision.json:qwen_region_qseed \
    --cache-group results/rule_free/llama_numeric.json:numeric_control \
    --out results/rule_free/noise_robustness.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import random
from pathlib import Path

import yaml

_spec = importlib.util.spec_from_file_location("rfa", Path(__file__).with_name("rule_free_audit.py"))
rfa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rfa)

FLIP = {"approve": "reject", "reject": "approve"}


def build_runs(groups, man, repo_root):
    """Per run: proxy preds, combos, and per-w columns of (cache key, cf-combo, rule label)."""
    from lorasteer.analysis.per_case import load_run
    from lorasteer.data.task_io import load_task_records
    out = {}
    for g in groups:
        pattern = os.path.expandvars(man["lofo_groups"][g]["runs"])
        rows = []
        for d in sorted(glob.glob(pattern)):
            run = load_run(d, repo_root)
            if run is None:
                continue
            recs = load_task_records(run.records_path)
            held = [r for r in run.rows if str(r.get("split")) == "cd"]
            if not held:
                continue
            first = recs[held[0]["index"]]
            factor, hv = rfa.factor_held(first)
            asset = rfa.ASSETS[rfa.asset_of(first)]
            keys = asset["keys"]
            cols = {}
            for w in asset["domains"][factor]:
                if w == hv:
                    continue
                col = []
                for r in held:
                    key = rfa.sha(rfa.counterfactual(recs[r["index"]]["prompt"], factor, hv, w))
                    combo = [str(r[k]) for k in keys]
                    combo[keys.index(factor)] = w
                    col.append((key, "|".join(combo), asset["label"](*combo)))
                cols[w] = col
            rows.append({"run": run.name, "spec": f"{factor}:{hv}",
                         "preds": [r["proxy"] for r in held],
                         "combos": ["|".join(str(r[k]) for k in keys) for r in held],
                         "cols": cols})
        out[g] = rows
    return out


def classify(row, labels, theta):
    ep = {w: [labels.get(k, "?") for k, _, _ in col] for w, col in row["cols"].items()}
    return rfa.verdict(row["preds"], ep, row["combos"], theta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-group", action="append", required=True,
                    help="CACHE.json:group1,group2 (groups from the per-case manifest)")
    ap.add_argument("--manifest", type=Path, default=Path("configs/analysis/per_case_verification.yaml"))
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    man = yaml.safe_load(args.manifest.read_text())
    theta = float(man["thresholds"]["single_substitution_min_match"])
    rng = random.Random(args.seed)
    report = {"theta": theta, "reps": args.reps, "rates": args.rates, "groups": {}}
    for spec in args.cache_group:
        cache_path, groups = spec.split(":")
        cache = json.loads(Path(cache_path).read_text())["labels"]
        runs = build_runs(groups.split(","), man, args.repo_root)
        for g, rows in runs.items():
            rule_lab = [{k: lab for col in row["cols"].values() for k, _, lab in col} for row in rows]
            # seen values tied for the best rule-derived match: any of them is a correct "best"
            ties = []
            for row, rl in zip(rows, rule_lab):
                m = {w: sum(p == rl[k] for p, (k, _, _) in zip(row["preds"], col)) for w, col in row["cols"].items()}
                ties.append({w for w, v in m.items() if v == max(m.values())})
            rule_at = {}

            def rule_verdicts(th):
                if th not in rule_at:
                    rule_at[th] = [classify(row, rl, th) for row, rl in zip(rows, rule_lab)]
                return rule_at[th]

            def concordance(vs, th):
                ref = rule_verdicts(th)
                return sum(a["verdict"] == b["verdict"] and (a["verdict"] == "none" or a["best"] in t)
                           for a, b, t in zip(vs, ref, ties)) / len(rows)

            clean_v = [classify(row, cache, theta) for row in rows]
            combo_keys: dict[str, set] = {}
            for row in rows:
                for col in row["cols"].values():
                    for k, c, _ in col:
                        combo_keys.setdefault(c, set()).add(k)
            gkeys = sorted({k for ks in combo_keys.values() for k in ks})
            res = {"runs": len(rows), "clean_concordance": concordance(clean_v, theta),
                   "rule_substitutions": sum(v["verdict"] != "none" for v in rule_verdicts(theta)),
                   "noise": {}}
            for mode in ("call", "combo"):
                for q in args.rates:
                    conc, subs, best, conc_adj, subs_adj = [], [], [], [], []
                    for _ in range(args.reps):
                        noisy = dict(cache)
                        if mode == "call":
                            flip = [k for k in gkeys if rng.random() < q]
                        else:
                            flip = [k for c in sorted(combo_keys) if rng.random() < q for k in combo_keys[c]]
                        for k in flip:
                            if noisy.get(k) in FLIP:
                                noisy[k] = FLIP[noisy[k]]
                        vs = [classify(row, noisy, theta) for row in rows]
                        va = [classify(row, noisy, theta - q) for row in rows]
                        conc.append(concordance(vs, theta))
                        conc_adj.append(concordance(va, theta - q))
                        subs.append(sum(v["verdict"] != "none" for v in vs) / len(rows))
                        subs_adj.append(sum(v["verdict"] != "none" for v in va) / len(rows))
                        best.append(sum(v["best_match"] for v in vs) / len(rows))
                    res["noise"][f"{mode}:{q}"] = {
                        "concordance": round(sum(conc) / len(conc), 4),
                        "concordance_min": round(min(conc), 4),
                        "substitution_share": round(sum(subs) / len(subs), 4),
                        "mean_best_match": round(sum(best) / len(best), 4),
                        "concordance_theta_minus_q": round(sum(conc_adj) / len(conc_adj), 4),
                        "concordance_theta_minus_q_min": round(min(conc_adj), 4),
                        "substitution_share_theta_minus_q": round(sum(subs_adj) / len(subs_adj), 4)}
            report["groups"][g] = res
            print(g, res["runs"], "clean", res["clean_concordance"],
                  {k: (v["concordance"], v["concordance_theta_minus_q"]) for k, v in res["noise"].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
