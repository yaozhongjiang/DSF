#!/usr/bin/env python3
"""Exact shared-index BA intervals for the CD and claims rows, from per-case predictions.

Replaces the conservative nested-alignment intervals of the paper's Appendix E
(scripts/conservative_shared_ci.py) with intervals computed from task_per_prompt.csv.
For every manifest group (configs/analysis/per_case_verification.yaml, ``ci_groups``)
runs are grouped by configuration name and budget, aligned across seeds per subset
(``cd``, ``hold:<type>``, ``all``), and each draw resamples one set of case indices
(and, separately, combination indices) shared by all seeds.

The output records, next to each exact interval, the conservative interval reported
in the paper and whether the exact one lies within it in width, which is the
property the conservative method guarantees in expectation.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from lorasteer.analysis.per_case import align, load_run, seed_summary, shared_index_ci, subset_filter

CLUSTER_KEYS = {
    "decision": ("seller", "category", "region", "risk"),
    "claims": ("claim_type", "jurisdiction", "prior_loss", "fraud_flag", "policy_tier"),
}


def expand(path: str) -> str:
    return os.path.expandvars(os.path.expanduser(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("configs/analysis/per_case_verification.yaml"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--groups", nargs="*")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    selected = [p for g in (args.groups or []) for p in str(g).split(",") if p]
    man = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    n_boot = args.n_boot or int(man.get("n_boot", 10_000))
    primary = man.get("primary_interval", "combo")
    out_path = args.out or Path(expand(man["outputs"]["ci"]))
    reported_path = man.get("reported_conservative")
    reported: dict[str, Any] = {}
    if reported_path and Path(expand(reported_path)).exists():
        reported = json.loads(Path(expand(reported_path)).read_text(encoding="utf-8"))

    results: dict[str, Any] = {"groups": {}, "missing": []}
    for gname, g in man["ci_groups"].items():
        if selected and gname not in selected:
            continue
        dirs = sorted(glob.glob(expand(g["runs"])))
        records = expand(g["records"]) if g.get("records") else None
        runs = [r for r in (load_run(d, args.repo_root, records) for d in dirs) if r is not None]
        if not runs:
            results["missing"].append({"group": gname, "runs": expand(g["runs"])})
            print(f"[missing] {gname}: no runs at {expand(g['runs'])}")
            continue
        by_cfg: dict[tuple[str, int], list] = defaultdict(list)
        for r in runs:
            by_cfg[(r.name, r.budget)].append(r)
        keys = CLUSTER_KEYS[g["asset_family"]]
        entries = {}
        for (name, budget), rs in sorted(by_cfg.items()):
            for subset in g["subsets"]:
                try:
                    al = align(rs, subset_filter(subset))
                except ValueError as exc:
                    print(f"[skip] {gname} {name} {budget} {subset}: {exc}")
                    continue
                if not al.victim:
                    continue
                combos = ["|".join(str(r.get(k, "")) for k in keys) for r in al.rows]
                entry = {
                    "method": name,
                    "budget": budget,
                    "subset": subset,
                    "n": len(al.victim),
                    "n_combos": len(set(combos)),
                    "seeds": al.seeds,
                    "victim_mismatch_across_seeds": al.victim_mismatch,
                    **seed_summary(al.victim, al.preds),
                    "BA_ci95_case_exact": shared_index_ci(al.victim, al.preds, n_boot=n_boot),
                    "BA_ci95_combo_exact": shared_index_ci(al.victim, al.preds, clusters=combos, n_boot=n_boot),
                    "primary_interval": primary,
                }
                entry["BA_ci95_primary"] = entry["BA_ci95_combo_exact" if primary == "combo" else "BA_ci95_case_exact"]
                entry["primary_excludes_chance"] = entry["BA_ci95_primary"][0] > 0.5
                key = f"{g.get('reported_suite', gname)}|{g.get('method_alias', {}).get(name, name)}|{budget}|{subset if subset != 'all' else 'ALL'}"
                if key in reported:
                    cons = reported[key]["nested"]
                    exact = entry["BA_ci95_case_exact"]
                    entry["BA_ci95_conservative_reported"] = cons
                    entry["exact_width_le_conservative"] = (exact[1] - exact[0]) <= (cons[1] - cons[0]) + 1e-3
                entries[f"{name}|{budget}|{subset}"] = entry
        results["groups"][gname] = entries
        print(f"\n== {gname}")
        for k, e in entries.items():
            cons = e.get("BA_ci95_conservative_reported", "-")
            print(
                f"  {k:48s} BA {e['BA_mean']:.3f}±{e['BA_std']:.3f} case{e['BA_ci95_case_exact']} "
                f"combo{e['BA_ci95_combo_exact']} conservative {cons}"
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    if results["missing"]:
        raise SystemExit(f"{len(results['missing'])} group(s) had no runs; see 'missing' in {out_path}")


if __name__ == "__main__":
    main()
