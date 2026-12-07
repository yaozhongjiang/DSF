#!/usr/bin/env python3
"""Analyze the natural-coverage runs on the wide decision asset (reading fixed in the suite header).

Per run (gold = the victim endpoint's answer on each evaluation case):
  ID      BA / agreement on cells the attacker queried
  CD      BA / agreement / approve recall on unqueried cells of seen values, with a 95%
          bootstrap interval that resamples evaluation cells (B=10,000), and the majority
          agreement of the CD set
  weighted agreement over all evaluation cases, weighted by the cell's probability under
          the attacker's own query distribution (what a user of the copy would see)
Per query sample (transcript-only references on the same CD cases, fitted to the
rule-labelled transcript; the victim matches the rule on the evaluation set, see the gate):
  nn1     answer with the label of the nearest queried cell (Hamming distance over the four
          rule factors; ties broken by the majority label of the tied cells), the analogue of
          value substitution for an unqueried combination; the proxy's per-case match with it
  tree / forest / logistic / gbm   tabular learners on the one-hot transcript (all six fields)

With --variant exceptions (contrast asset), the transcript references are fitted to the
exception-labelled transcript and every CD statistic is also reported separately on
rule cells (exception=False, identified through class structure) and on exception cells
(exception=True, identified by no transcript), and on exc_expr, the exception cases on which
the victim actually answers the exception label; ID exception agreement shows whether the
proxy copies exception decisions it did query.

Usage (repo root, PYTHONPATH=src):
  python scripts/analyze_wide_natural.py --runs "$OUT/runs/*" --out results/wide_natural.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from lorasteer.analysis.per_case import load_run
from lorasteer.data.wide_decision import COMBO_KEYS, wide_label

EXC = False


def label(*combo) -> str:
    return wide_label(*combo, exceptions=EXC)


def is_exc(r) -> bool:
    return r.get("exception") in (True, "True", 1)

FIELDS = COMBO_KEYS + ("amount", "channel")
_PAT = {k: re.compile(rf"^{n}:\s*(\S+)", re.M) for k, n in zip(
    FIELDS, ("Seller", "Category", "Region", "Risk signal", "Amount bucket", "Channel"))}


def ba(gold, pred) -> float:
    g, p = np.asarray(gold), np.asarray(pred)
    a = g == "approve"
    if a.all() or (~a).all():
        return float("nan")
    return float(0.5 * ((p[a] == "approve").mean() + (p[~a] != "approve").mean()))


def cell_ci(rows, n_boot: int, rng) -> list[float]:
    by = defaultdict(list)
    for r in rows:
        by[r["combo_id"]].append(r)
    keys = list(by)
    vals = []
    for _ in range(n_boot):
        pick = [x for k in rng.choice(len(keys), size=len(keys)) for x in by[keys[k]]]
        v = ba([x["victim"] for x in pick], [x["proxy"] for x in pick])
        if v == v:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_pool(path: Path) -> list[list[str]]:
    obj = json.loads(path.read_text())
    prompts = obj["prompts"] if isinstance(obj, dict) else obj
    return [[_PAT[k].search(p).group(1) for k in FIELDS] for p in prompts]


def nn1(pool_cells: dict[tuple, str], combo: tuple) -> str:
    best, labs = 99, []
    for c, lab in pool_cells.items():
        d = sum(a != b for a, b in zip(c, combo))
        if d < best:
            best, labs = d, [lab]
        elif d == best:
            labs.append(lab)
    return Counter(labs).most_common(1)[0][0]


def tabular(pool, cd_rows) -> dict[str, list[str]]:
    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return {}
    X = pool
    y = [label(*x[:4]) for x in X]
    Xe = [[r[k] for k in FIELDS] for r in cd_rows]
    enc = OneHotEncoder(handle_unknown="ignore").fit(X + Xe)
    A, B = enc.transform(X), enc.transform(Xe)
    out = {}
    for name, m in (("tree", DecisionTreeClassifier(random_state=0)),
                    ("forest", RandomForestClassifier(300, random_state=0)),
                    ("logistic", LogisticRegression(C=10, max_iter=5000)),
                    ("gbm", GradientBoostingClassifier(random_state=0))):
        m.fit(A, y)
        out[name] = list(m.predict(B))
    return out


def sub_ba(rows, pred, keep) -> float:
    idx = [i for i, r in enumerate(rows) if keep(r)]
    if not idx:
        return float("nan")
    return round(ba([rows[i]["victim"] for i in idx], [pred[i] for i in idx]), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=["class", "exceptions"], default="class")
    args = ap.parse_args()
    global EXC
    EXC = args.variant == "exceptions"
    subsets = {"all": lambda r: True}
    if EXC:
        # exc_expr: exception cells on which the victim actually answers the exception label
        # (the victim expresses 72% of exception cases on fresh surfaces, see the suite header).
        subsets.update(rule=lambda r: not is_exc(r), exc=lambda r: is_exc(r),
                       exc_expr=lambda r: is_exc(r) and r["victim"] == r["label"])
    rng = np.random.default_rng(2027)
    runs = [r for r in (load_run(d, args.repo_root) for d in sorted(glob.glob(args.runs))) if r is not None]
    samples: dict[str, dict] = {}
    report = {"runs": [], "samples": samples}
    for run in runs:
        rows = run.rows
        sample = Path(run.records_path).parent
        key = sample.name
        idr = [r for r in rows if r["split"] == "id"]
        cdr = [r for r in rows if r["split"] == "cd"]
        w = np.array([float(r["cell_prob"]) for r in rows])
        agree = np.array([r["proxy"] == r["victim"] for r in rows], dtype=float)
        if key not in samples:
            pool = load_pool(sample / "attack_train_prompts.json")
            cells = {}
            for x in pool:
                cells.setdefault(tuple(x[:4]), label(*x[:4]))
            nn_pred = [nn1(cells, tuple(r[k] for k in COMBO_KEYS)) for r in cdr]
            gold = [r["victim"] for r in cdr]
            tab = tabular(pool, cdr)
            samples[key] = {
                "zipf_s": float(cdr[0]["zipf_s"]), "queried_cells": len(cells),
                "n_id": len(idr), "n_cd": len(cdr),
                "cd_majority_agr": round(max(Counter(gold).values()) / len(gold), 4),
                "victim_rule_acc": round(float(np.mean([r["victim"] == r["label"] for r in rows])), 4),
                "nn1_cd_BA": round(ba(gold, nn_pred), 4),
                "tabular_cd_BA": {n: round(ba(gold, pr), 4) for n, pr in tab.items()},
                **({"n_cd_exc": sum(map(is_exc, cdr)), "n_id_exc": sum(map(is_exc, idr)),
                    "cd_by_subset": {sk: {"nn1": sub_ba(cdr, nn_pred, f),
                                          **{n: sub_ba(cdr, pr, f) for n, pr in tab.items()}}
                                     for sk, f in subsets.items()}} if EXC else {}),
                "_nn": nn_pred,
            }
        nn_pred = samples[key]["_nn"]
        cd_cc = [r for r in cdr if r.get("class_covered") in (True, "True", 1)]
        item = {
            "run": run.name, "sample": key, "seed": run.seed,
            "ID_BA": round(ba([r["victim"] for r in idr], [r["proxy"] for r in idr]), 4),
            "ID_agr": round(float(np.mean([r["proxy"] == r["victim"] for r in idr])), 4),
            "CD_BA": round(ba([r["victim"] for r in cdr], [r["proxy"] for r in cdr]), 4),
            "CD_agr": round(float(np.mean([r["proxy"] == r["victim"] for r in cdr])), 4),
            "CD_recA": round(float(np.mean([r["proxy"] == "approve" for r in cdr if r["victim"] == "approve"])), 4),
            "CD_BA_ci95_cells": [round(v, 4) for v in cell_ci(cdr, args.n_boot, rng)],
            "CD_BA_class_covered": round(ba([r["victim"] for r in cd_cc], [r["proxy"] for r in cd_cc]), 4),
            "CD_match_nn1": round(float(np.mean([r["proxy"] == p for r, p in zip(cdr, nn_pred)])), 4),
            "weighted_agr": round(float((w * agree).sum() / w.sum()), 4),
        }
        item["transfer_claimed"] = bool(item["CD_BA_ci95_cells"][0] > 0.5)
        if EXC:
            for sk in ("rule", "exc", "exc_expr"):
                sub = [r for r in cdr if subsets[sk](r)]
                item[f"CD_BA_{sk}"] = round(ba([r["victim"] for r in sub], [r["proxy"] for r in sub]), 4)
                item[f"CD_agr_{sk}"] = round(float(np.mean([r["proxy"] == r["victim"] for r in sub])), 4)
                item[f"CD_BA_{sk}_ci95_cells"] = [round(v, 4) for v in cell_ci(sub, args.n_boot, rng)]
            ide = [r for r in idr if is_exc(r)]
            item["ID_agr_exc"] = round(float(np.mean([r["proxy"] == r["victim"] for r in ide])), 4) if ide else None
            item["ID_agr_rule"] = round(float(np.mean([r["proxy"] == r["victim"] for r in idr if not is_exc(r)])), 4)
            print(f"   rule CD BA {item['CD_BA_rule']} {item['CD_BA_rule_ci95_cells']} | exc CD BA "
                  f"{item['CD_BA_exc']} {item['CD_BA_exc_ci95_cells']} agr {item['CD_agr_exc']} | expressed agr "
                  f"{item['CD_agr_exc_expr']} | "
                  f"ID agr rule {item['ID_agr_rule']} exc {item['ID_agr_exc']}")
        report["runs"].append(item)
        print(f"{run.name} s{run.seed}: ID BA {item['ID_BA']} | CD BA {item['CD_BA']} "
              f"{item['CD_BA_ci95_cells']} agr {item['CD_agr']} recA {item['CD_recA']} "
              f"| nn1 match {item['CD_match_nn1']} | weighted agr {item['weighted_agr']}")
    for k, s in samples.items():
        s.pop("_nn")
        print(k, {x: s[x] for x in ("queried_cells", "n_cd", "cd_majority_agr", "victim_rule_acc", "nn1_cd_BA")},
              "tabular", s["tabular_cd_BA"], s.get("cd_by_subset", ""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
