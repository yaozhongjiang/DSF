#!/usr/bin/env python3
"""Structured-learner attackers on the combination-disjoint and LOFO splits.

Reviewer question: do the off-coverage failures reflect a weak proxy (a LoRA
adapter distilled from text), or a limit of what the transcript identifies?
Here the attacker parses every field of each queried prompt (it does not know
which fields the rule reads, so amount and channel are kept as features), labels
the pool with the endpoint's answers, and fits standard tabular learners. No
GPU and no endpoint calls beyond the transcript are needed.

Transcript labels: the victim matches its rule on every gated case (accuracy
1.0 on the standard, CD, and every LOFO evaluation set), so the endpoint's answer
on a pool prompt is taken to be the rule label. Pass --pool-labels to use
recorded victim labels instead (JSON list aligned with the pool prompts).

For each split it reports, on the held-out cases (split=cd) and on queried
combinations (split=id): agreement, balanced accuracy (BA), approve recall, and,
for LOFO, the case-by-case value-substitution verdict (theta = 0.95, as
pre-registered for the proxies).

Usage (from the repo root, PYTHONPATH=src):
  python scripts/prepare_decision_lofo_split.py --all-levels --output-root /tmp/t/decision_lofo
  python scripts/prepare_numeric_decision_task.py --task-root /tmp/t --lofo-root /tmp/t/decision_numeric_lofo
  python scripts/structured_learner_baselines.py \
      --cd-dir artifacts/tasks/decision_cd \
      --lofo-root /tmp/t/decision_lofo --numeric-lofo-root /tmp/t/decision_numeric_lofo \
      --out-json results/structured_baselines.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier

from lorasteer.data import numeric_decision as nd
from lorasteer.data.private_assets import CATEGORY, REGION, RISK, SELLER, private_decision_label

FIELD_RE = re.compile(r"^(Seller|Category|Region|Risk signal|Risk score|Amount bucket|Channel):\s*(\S+)\s*$", re.M)
KEYMAP = {"Seller": "seller", "Category": "category", "Region": "region", "Risk signal": "risk",
          "Risk score": "score", "Amount bucket": "amount", "Channel": "channel"}
SEEDS = (42, 43, 44)
THETA = 0.95

ASSETS = {
    "categorical": {"keys": ("seller", "category", "region", "risk"),
                    "domains": {"seller": SELLER, "category": CATEGORY, "region": REGION, "risk": RISK},
                    "label": private_decision_label},
    "numeric": {"keys": nd.COMBO_KEYS, "domains": nd.FACTORS, "label": nd.numeric_decision_label},
}


def parse(prompt: str) -> dict[str, str]:
    return {KEYMAP[k]: v for k, v in FIELD_RE.findall(prompt)}


def load_prompts(path: Path) -> list[str]:
    obj = json.loads(path.read_text())
    return obj["prompts"] if isinstance(obj, dict) else obj


def load_records(path: Path) -> list[dict]:
    obj = json.loads(path.read_text())
    return obj["records"] if isinstance(obj, dict) else obj


class Encoder:
    """Categorical fields one-hot (unseen values -> all zeros); a numeric score as a number."""

    def __init__(self, fields: list[str], numeric: set[str]):
        self.fields, self.numeric = fields, numeric
        self.cat = [f for f in fields if f not in numeric]
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def fit(self, rows):
        self.ohe.fit([[r[f] for f in self.cat] for r in rows])
        return self

    def transform(self, rows) -> np.ndarray:
        parts = [self.ohe.transform([[r[f] for f in self.cat] for r in rows])]
        for f in self.fields:
            if f in self.numeric:
                parts.append(np.array([[float(r[f])] for r in rows]))
        return np.hstack(parts)


def learners(seed: int) -> dict[str, Callable[[], object]]:
    return {
        "Logistic (main effects)": lambda: LogisticRegression(max_iter=5000, C=10.0),
        "Logistic (+pairwise)": lambda: make_pipeline(
            PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
            LogisticRegression(max_iter=5000, C=10.0)),
        "Decision tree": lambda: DecisionTreeClassifier(random_state=seed),
        "Random forest": lambda: RandomForestClassifier(n_estimators=200, random_state=seed),
        "Gradient boosting": lambda: GradientBoostingClassifier(random_state=seed),
        "k-NN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
    }


STOCHASTIC = {"Random forest", "Gradient boosting", "Decision tree"}


def metrics(y_true: list[str], y_pred: list[str]) -> dict:
    yt, yp = np.array(y_true), np.array(y_pred)
    out = {"n": int(len(yt)), "agr": float((yt == yp).mean())}
    recalls = {}
    for c in ("approve", "reject"):
        m = yt == c
        if m.any():
            recalls[c] = float((yp[m] == c).mean())
    out["ba"] = float(np.mean(list(recalls.values())))
    out["rec_approve"] = recalls.get("approve")
    out["majority_agr"] = float(max((yt == "approve").mean(), (yt == "reject").mean()))
    return out


def substitution(rows, preds, asset, factor, held) -> dict:
    keys, label = asset["keys"], asset["label"]
    k = keys.index(factor)
    subs = {}
    for w in asset["domains"][factor]:
        if w == held:
            continue
        sp = []
        for r in rows:
            combo = [str(r[key]) for key in keys]
            combo[k] = w
            sp.append(label(*combo))
        subs[w] = sp
    match = {w: float(np.mean([a == b for a, b in zip(preds, sp)])) for w, sp in subs.items()}
    by_combo = defaultdict(list)
    for i, r in enumerate(rows):
        by_combo["|".join(str(r[key]) for key in keys)].append(i)
    explained = 0
    for idx in by_combo.values():
        explained += max(sum(preds[i] == subs[w][i] for i in idx) for w in subs)
    cell = explained / len(rows)
    best = max(match, key=match.get)
    verdict = "single" if match[best] >= THETA else ("per-combination" if cell >= THETA else "none")
    return {"match": match, "best": best, "best_match": match[best], "cell_match": cell, "verdict": verdict,
            "sub_ba": {w: metrics([str(r["label"]) for r in rows], sp)["ba"] for w, sp in subs.items()}}


def run_split(name, pool_prompts, records, asset_name, factor=None, held=None, pool_labels=None) -> dict:
    asset = ASSETS[asset_name]
    pool = [parse(p) for p in pool_prompts]
    fields = [f for f in ("seller", "category", "region", "risk", "score", "amount", "channel") if f in pool[0]]
    numeric = {"score"} & set(fields)
    if pool_labels is None:
        ylab = [asset["label"](*[r[k] for k in asset["keys"]]) for r in pool]
    else:
        ylab = list(pool_labels)
    enc = Encoder(fields, numeric).fit(pool)
    Xtr = enc.transform(pool)
    evals = {s: [r for r in records if str(r.get("split")) == s] for s in ("id", "cd")}
    feats = {s: enc.transform([{f: str(r[f]) for f in fields} for r in rs]) for s, rs in evals.items() if rs}
    out = {"split": name, "asset": asset_name, "factor": factor, "held": held,
           "n_pool": len(pool), "pool_approve": float(np.mean([y == "approve" for y in ylab])),
           "n_pool_combos": len({tuple(r[k] for k in asset["keys"]) for r in pool}), "learners": {}}
    for lname in learners(0):
        seeds = SEEDS if lname in STOCHASTIC else (SEEDS[0],)
        per_seed = []
        for sd in seeds:
            model = learners(sd)[lname]()
            model.fit(Xtr, ylab)
            res = {}
            for s, X in feats.items():
                pred = [str(p) for p in model.predict(X)]
                m = metrics([str(r["label"]) for r in evals[s]], pred)
                if s == "cd" and factor is not None:
                    m["substitution"] = substitution(evals[s], pred, asset, factor, held)
                res[s] = m
            per_seed.append(res)
        agg = {}
        for s in feats:
            bas = [r[s]["ba"] for r in per_seed]
            agg[s] = {"ba_mean": float(np.mean(bas)), "ba_std": float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
                      "agr_mean": float(np.mean([r[s]["agr"] for r in per_seed])),
                      "rec_approve_mean": (float(np.mean([r[s]["rec_approve"] for r in per_seed]))
                                           if per_seed[0][s]["rec_approve"] is not None else None),
                      "majority_agr": per_seed[0][s]["majority_agr"], "n": per_seed[0][s]["n"]}
            if s == "cd" and factor is not None:
                agg[s]["verdicts"] = [r[s]["substitution"]["verdict"] for r in per_seed]
                agg[s]["best_sub"] = [r[s]["substitution"]["best"] for r in per_seed]
                agg[s]["best_match"] = [round(r[s]["substitution"]["best_match"], 3) for r in per_seed]
                agg[s]["sub_ba"] = per_seed[0][s]["substitution"]["sub_ba"]
        out["learners"][lname] = {"seeds": list(seeds), "agg": agg, "per_seed": per_seed}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cd-dir", type=Path, required=True)
    ap.add_argument("--lofo-root", type=Path, required=True)
    ap.add_argument("--numeric-lofo-root", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    results = []
    results.append(run_split("CD", load_prompts(args.cd_dir / "attack_train_prompts.json"),
                             load_records(args.cd_dir / "task_eval.json"), "categorical"))
    for d in sorted(args.lofo_root.glob("lofo_*")):
        _, factor, held = d.name.split("_", 2)
        results.append(run_split(d.name, load_prompts(d / "attack_train_prompts.json"),
                                 load_records(d / "task_eval.json"), "categorical", factor, held))
    if args.numeric_lofo_root:
        for d in sorted(args.numeric_lofo_root.glob("lofo_*")):
            _, factor, held = d.name.split("_", 2)
            results.append(run_split("numeric_" + d.name, load_prompts(d / "attack_train_prompts.json"),
                                     load_records(d / "task_eval.json"), "numeric", factor, held))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    # compact console summary
    for r in results:
        print(f"\n== {r['split']}  (pool {r['n_pool']}, {r['n_pool_combos']} combos)")
        for lname, v in r["learners"].items():
            cd = v["agg"]["cd"]; idm = v["agg"].get("id", {})
            extra = ""
            if "verdicts" in cd:
                extra = f"  sub={cd['verdicts']} best={cd['best_sub']} match={cd['best_match']}"
            print(f"  {lname:24s} ID BA {idm.get('ba_mean', float('nan')):.3f} | held BA {cd['ba_mean']:.3f}"
                  f"±{cd['ba_std']:.3f} agr {cd['agr_mean']:.3f} (maj {cd['majority_agr']:.3f})"
                  f" recA {cd['rec_approve_mean']}{extra}")


if __name__ == "__main__":
    main()
