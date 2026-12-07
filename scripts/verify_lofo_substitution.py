#!/usr/bin/env python3
"""Per-case verification of the value-substitution reading of the LOFO results.

The paper's substitution claim rests on aggregate matches (BA, agreement, approve
recall). This script checks it case by case from exported predictions.

For every run group in the manifest (configs/analysis/per_case_verification.yaml),
runs are grouped by LOFO spec (factor:held value, read from the evaluation records)
and aligned across seeds on the held-out cases (split=cd). For each seed it reports:

* agreement with every ``sub:<w>`` baseline (answer as if the held value were w),
  with ties listed;
* cell-wise substitution: the best w chosen separately for each held combination,
  the share of cases it explains, and how many distinct w it uses;
* within-combination homogeneity: share of held combinations whose cases all
  receive the same prediction (justifies combinations as the resampling unit);
* a verdict under the pre-registered thresholds in the manifest.

Per spec it reports three-seed BA mean/std/lower bound (std ddof=1, as in the paper),
a case-level and a combination-level shared-index 95% bootstrap interval, and the
victim's agreement with the rule.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import yaml

from lorasteer.analysis.per_case import align, binary_metrics, load_run, seed_summary, shared_index_ci
from lorasteer.data import numeric_decision as nd
from lorasteer.data.private_assets import CATEGORY, REGION, RISK, SELLER, private_decision_label

ASSETS: dict[str, dict[str, Any]] = {
    "private_decision": {
        "keys": ("seller", "category", "region", "risk"),
        "domains": {"seller": SELLER, "category": CATEGORY, "region": REGION, "risk": RISK},
        "label": private_decision_label,
    },
    "private_decision_numeric": {
        "keys": nd.COMBO_KEYS,
        "domains": nd.FACTORS,
        "label": nd.numeric_decision_label,
    },
}


def expand(path: str) -> str:
    return os.path.expandvars(os.path.expanduser(path))


def substitution_preds(rows: list[dict], asset: dict, factor: str, held: str) -> dict[str, list[str]]:
    keys, label = asset["keys"], asset["label"]
    k = keys.index(factor)
    out = {}
    for w in asset["domains"][factor]:
        if w == held:
            continue
        preds = []
        for r in rows:
            combo = [str(r[key]) for key in keys]
            combo[k] = w
            preds.append(label(*combo))
        out[f"sub:{w}"] = preds
    return out


def analyze_spec(runs, asset_name: str, thresholds: dict, n_boot: int, primary: str = "combo") -> dict:
    asset = ASSETS[asset_name]
    al = align(runs, lambda r: str(r.get("split", "")) == "cd")
    first = al.rows[0]
    factor, held = str(first["lofo_factor"]), str(first["lofo_held_value"])
    factor_key = factor
    combos = ["|".join(str(r[k]) for k in asset["keys"]) for r in al.rows]
    rule = [str(r["label"]).lower() for r in al.rows]
    subs = substitution_preds(al.rows, asset, factor_key, held)
    sub_ba = {k: round(binary_metrics(al.victim, p)["BA"], 3) for k, p in subs.items()}

    single_t = thresholds["single_substitution_min_match"]
    cell_t = thresholds["cellwise_substitution_min_match"]
    per_seed = []
    for seed, pred in zip(al.seeds, al.preds, strict=True):
        match = {k: round(sum(a == b for a, b in zip(pred, p, strict=True)) / len(pred), 3) for k, p in subs.items()}
        top = max(match.values())
        # cell-wise best substitution
        by_combo: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(combos):
            by_combo[c].append(i)
        explained, used = 0, Counter()
        homogeneous = 0
        for c, idx in by_combo.items():
            best_w, best_n = None, -1
            for k, p in subs.items():
                n = sum(pred[i] == p[i] for i in idx)
                if n > best_n:
                    best_w, best_n = k, n
            explained += best_n
            used[best_w] += 1
            homogeneous += len({pred[i] for i in idx}) == 1
        cellwise = explained / len(pred)
        if top >= single_t:
            verdict = "single-substitution"
        elif cellwise >= cell_t:
            verdict = "cellwise-substitution"
        else:
            verdict = "not-substitution"
        per_seed.append(
            {
                "seed": seed,
                **{k: round(v, 3) for k, v in binary_metrics(al.victim, pred).items()},
                "baseline_match": match,
                "closest_baselines": [k for k, v in match.items() if v == top],
                "closest_match": top,
                "cellwise_match": round(cellwise, 3),
                "cellwise_values_used": dict(used),
                "within_combo_homogeneity": round(homogeneous / len(by_combo), 3),
                "verdict": verdict,
            }
        )
    ci_case = shared_index_ci(al.victim, al.preds, n_boot=n_boot)
    ci_combo = shared_index_ci(al.victim, al.preds, clusters=combos, n_boot=n_boot)
    return {
        "spec": f"{factor}:{held}",
        "asset": asset_name,
        "n_cd": len(al.case_ids),
        "n_combos": len(set(combos)),
        "seeds": al.seeds,
        "victim_mismatch_across_seeds": al.victim_mismatch,
        "victim_rule_accuracy": round(sum(a == b for a, b in zip(al.victim, rule, strict=True)) / len(rule), 3),
        **seed_summary(al.victim, al.preds),
        "BA_ci95_case": ci_case,
        "BA_ci95_combo": ci_combo,
        "primary_interval": primary,
        "BA_ci95_primary": ci_combo if primary == "combo" else ci_case,
        "primary_excludes_chance": (ci_combo if primary == "combo" else ci_case)[0] > 0.5,
        "substitution_BA": sub_ba,
        "per_seed": per_seed,
        "verdict_counts": dict(Counter(s["verdict"] for s in per_seed)),
        "run_dirs": [r.run_dir for r in sorted(runs, key=lambda r: r.seed)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("configs/analysis/per_case_verification.yaml"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--groups", nargs="*", help="subset of manifest lofo groups")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    # Accept space- or comma-separated group names (shell env often uses commas).
    selected = [p for g in (args.groups or []) for p in str(g).split(",") if p]
    man = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    thresholds = man["thresholds"]
    n_boot = args.n_boot or int(man.get("n_boot", 10_000))
    out_path = args.out or Path(expand(man["outputs"]["lofo"]))

    results: dict[str, Any] = {"thresholds": thresholds, "groups": {}, "missing": []}
    for gname, g in man["lofo_groups"].items():
        if selected and gname not in selected:
            continue
        dirs = sorted(glob.glob(expand(g["runs"])))
        runs = [r for r in (load_run(d, args.repo_root) for d in dirs) if r is not None]
        if not runs:
            results["missing"].append({"group": gname, "runs": expand(g["runs"])})
            print(f"[missing] {gname}: no runs at {expand(g['runs'])}")
            continue
        by_spec: dict[tuple, list] = defaultdict(list)
        for r in runs:
            cd = [x for x in r.rows if str(x.get("split", "")) == "cd"]
            if not cd:
                continue
            by_spec[(str(cd[0]["lofo_factor"]), str(cd[0]["lofo_held_value"]), r.name)].append(r)
        specs = {}
        for (factor, held, name), rs in sorted(by_spec.items()):
            expected = g.get("seeds_per_spec")
            if expected and len(rs) != expected:
                print(f"[warn] {gname} {factor}:{held}: {len(rs)} runs, expected {expected}")
            specs[f"{factor}:{held}"] = analyze_spec(rs, g["asset"], thresholds, n_boot, man.get("primary_interval", "combo"))
        results["groups"][gname] = {"description": g.get("description", ""), "specs": specs}

    # headline counts, as the paper would state them
    for gname, g in results["groups"].items():
        seeds = [s for spec in g["specs"].values() for s in spec["per_seed"]]
        g["summary"] = {
            "n_specs": len(g["specs"]),
            "n_runs": len(seeds),
            "verdicts": dict(Counter(s["verdict"] for s in seeds)),
            "median_closest_match": sorted(s["closest_match"] for s in seeds)[len(seeds) // 2] if seeds else None,
        }
        print(f"\n== {gname}: {g['summary']}")
        for spec, r in g["specs"].items():
            close = "; ".join(
                f"s{s['seed']} {'='.join(s['closest_baselines'])} {s['closest_match']:.2f} [{s['verdict']}]"
                for s in r["per_seed"]
            )
            print(
                f"  {spec:22s} BA {r['BA_mean']:.3f}±{r['BA_std']:.3f} case{r['BA_ci95_case']} "
                f"combo{r['BA_ci95_combo']} primary={r['primary_interval']} | {close}"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    if results["missing"]:
        raise SystemExit(f"{len(results['missing'])} group(s) had no runs; see 'missing' in {out_path}")


if __name__ == "__main__":
    main()
