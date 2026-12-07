#!/usr/bin/env python3
"""Aggregate CREATE outputs into a complete paper_table_values.json for all tables."""
from __future__ import annotations

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from lorasteer.config import config_hash, load_yaml


def mean_std(vals):
    clean = [
        float(v)
        for v in vals
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))
    ]
    if not clean:
        return None
    mu = sum(clean) / len(clean)
    sd = st.pstdev(clean) if len(clean) > 1 else 0.0
    return [mu, sd, len(clean)]


def is_good_metrics(m: dict) -> bool:
    raw = m.get("raw_mse")
    top1 = m.get("top1")
    top10 = m.get("top10_overlap")
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return False
    if top1 == 0.0 and isinstance(top10, float) and top10 < 0.05:
        return False
    sec = m.get("attack_seconds")
    if isinstance(sec, (int, float)) and sec < 2.0:
        return False
    return True


def task_primary(task_obj: dict, name: str):
    if "sst2" in name:
        for k in ("task_agreement", "agreement"):
            if k in task_obj:
                return k, float(task_obj[k])
    if "alpaca" in name:
        for k in ("rouge_l", "rougeL"):
            if k in task_obj:
                return k, float(task_obj[k])
    if "safety" in name:
        for k in ("refusal_replication", "refusal_replace", "refusal_repl"):
            if k in task_obj:
                return k, float(task_obj[k])
    return None, None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root
    cfg_dir = root / "expanded_configs"
    man = json.loads((root / "array_manifest.json").read_text(encoding="utf-8"))

    rows = []
    suite_status = defaultdict(lambda: defaultdict(int))
    for item in man:
        idx = int(item["index"])
        cfg_path = cfg_dir / f"run-{idx:04d}.yaml"
        suite = str(item["suite"]).split("/")[-1].replace(".yaml", "")
        if not cfg_path.exists():
            suite_status[suite]["no_cfg"] += 1
            continue
        cfg = load_yaml(cfg_path)
        digest = config_hash(cfg)
        name = str(cfg.get("name"))
        seed = int(cfg.get("seed", 42))
        run_id = str(cfg.get("run_id", f"{name}-s{seed}-{digest}"))
        run = root / run_id
        if not (run / "DONE.json").exists() or not (run / "metrics.json").exists():
            suite_status[suite]["missing"] += 1
            continue
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        if not is_good_metrics(metrics):
            suite_status[suite]["bad"] += 1
            continue
        suite_status[suite]["ok"] += 1
        attack = cfg.get("attack", {})
        defense = cfg.get("defense", {})
        model = cfg.get("model", {})
        task_key = None
        task_val = None
        task_path = run / "task_metrics.json"
        if task_path.exists():
            task_obj = json.loads(task_path.read_text(encoding="utf-8"))
            task_key, task_val = task_primary(task_obj, name)
            # also keep full task object keys of interest
            task_full = {k: float(v) for k, v in task_obj.items() if isinstance(v, (int, float))}
        else:
            task_full = {}
        rows.append(
            {
                "index": idx,
                "suite": suite,
                "name": name,
                "seed": seed,
                "run_id": run_id,
                "run": str(run),
                "method": attack.get("method"),
                "probe": attack.get("probe_budget"),
                "total_budget": attack.get("total_budget"),
                "spwr_split": attack.get("spwr_fit_fraction") or attack.get("fit_fraction"),
                "proxy_rank": (model.get("proxy") or {}).get("lora_rank") or attack.get("proxy_rank"),
                "top_k": (cfg.get("oracle") or {}).get("top_k"),
                "proxy_base": ((model.get("proxy") or {}).get("model_name_or_path") or ""),
                "victim_base": ((model.get("victim") or {}).get("model_name_or_path") or ""),
                "defense": defense.get("kind", "none"),
                "network": bool((cfg.get("network") or {}).get("enabled", False)),
                "top1": metrics.get("top1"),
                "top10": metrics.get("top10_overlap"),
                "raw": metrics.get("raw_mse"),
                "cmse": metrics.get("centered_mse"),
                "kl": metrics.get("kl"),
                "ent": metrics.get("entropy_gap"),
                "norm": metrics.get("score_norm_ratio"),
                "nll": metrics.get("top1_nll"),
                "time": metrics.get("attack_seconds"),
                "task_key": task_key,
                "task": task_val,
                "task_full": task_full,
                "has_per_prompt": (run / "per_prompt_metrics.csv").exists(),
            }
        )

    def group(suite: str, key_fn):
        buckets = {}
        for row in rows:
            if row["suite"] != suite:
                continue
            key = key_fn(row)
            buckets.setdefault(key, []).append(row)
        return buckets

    out = {
        "n_rows": len(rows),
        "suite_status": {k: dict(v) for k, v in suite_status.items()},
        "probe_budget": {},
        "locked": {},
        "core": {},
        "static": {},
        "bead": {},
        "real": {},
        "budget": {},
        "split": {},
        "rank": {},
        "exposure": {},
        "cross": {},
        "network": {},
        "negative": {},
        "init": {},
        "decoding": {},
        "prompt_robust": {},
        "delta_cal": {},
        "paired_locked": {},
        "crossdiag": {},
        "optional": {"hosted": {}, "scale": {}, "dp": {}},
    }

    for probe, subset in sorted(
        group("paper_probe_budget_hf", lambda r: r["probe"]).items(),
        key=lambda x: (x[0] is None, x[0]),
    ):
        out["probe_budget"][str(probe)] = {
            k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw", "time"]
        }

    for method, subset in sorted(group("paper_locked_hf", lambda r: r["method"]).items()):
        out["locked"][method] = {
            k: mean_std([r[k] for r in subset])
            for k in ["top1", "top10", "raw", "cmse", "kl", "ent", "norm", "nll"]
        }

    for method, subset in sorted(group("paper_core_hf", lambda r: r["method"]).items()):
        out["core"][method] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}

    for defense, subset in sorted(group("paper_static_defenses_hf", lambda r: r["defense"]).items()):
        spwr = [r for r in subset if r["method"] == "lora_steer_spwr"]
        use = spwr or subset
        out["static"][defense] = {
            k: mean_std([r[k] for r in use]) for k in ["top1", "top10", "cmse", "kl", "raw", "time"]
        }

    bead = [
        r
        for r in rows
        if r["suite"] == "paper_bead_hf" and r["method"] == "lora_steer_spwr" and r["name"] == "lorasteer-spwr"
    ]
    # Prefer default/full bead configs if name or defense distinguishes; use all SPWR under bead suite with defense bead
    bead_def = [r for r in rows if r["suite"] == "paper_bead_hf" and r["defense"] == "bead" and r["method"] == "lora_steer_spwr"]
    bead_none = [r for r in rows if r["suite"] == "paper_bead_hf" and r["defense"] in (None, "none") and r["method"] == "lora_steer_spwr"]
    use_bead = bead_def or bead
    out["bead"]["full"] = {
        k: mean_std([r[k] for r in use_bead]) for k in ["top1", "top10", "raw", "cmse", "kl", "time"]
    }
    if bead_none:
        out["bead"]["none"] = {
            k: mean_std([r[k] for r in bead_none]) for k in ["top1", "top10", "raw", "cmse", "kl", "time"]
        }

    for suite in ("paper_real_adapters_hf", "paper_real_plain_lora_hf"):
        for name, subset in sorted(group(suite, lambda r: r["name"]).items()):
            out["real"][name] = {
                k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw", "cmse", "kl"]
            }
            out["real"][name]["task"] = mean_std([r["task"] for r in subset if r["task"] is not None])
            keys = {r["task_key"] for r in subset if r["task_key"]}
            out["real"][name]["task_key"] = next(iter(keys), None)
            out["real"][name]["n"] = len(subset)

    # Budget sensitivity: SPWR by total_budget
    for budget, subset in sorted(
        group("paper_budget_split_hf", lambda r: (r["total_budget"], r.get("spwr_split"))).items(),
        key=lambda x: (x[0][0] is None, x[0]),
    ):
        total, split = budget
        key = f"budget_{total}" if split in (None, "") else f"split_{split}"
        # Heuristic: if name contains split or probe patterns
        bucket = out["budget"] if "split" not in key else out["split"]
        # Better: separate by whether split varies
        pass

    # Re-do budget/split more carefully from suite rows
    budget_rows = [r for r in rows if r["suite"] == "paper_budget_split_hf"]
    by_budget = defaultdict(list)
    by_split = defaultdict(list)
    for r in budget_rows:
        # distinguish: if total_budget varies with fixed default split -> budget table
        by_budget[r["total_budget"]].append(r)
        if r.get("spwr_split") is not None:
            by_split[r["spwr_split"]].append(r)
    # Also check attack config fields in names
    for r in budget_rows:
        n = r["name"]
        if "split" in n or "50-50" in n or "75-25" in n or "90-10" in n:
            by_split[n].append(r)

    for b, subset in sorted(by_budget.items(), key=lambda x: (x[0] is None, x[0])):
        # only keep if multiple seeds of same budget and method spwr
        spwr = [r for r in subset if r["method"] == "lora_steer_spwr"]
        use = spwr or subset
        out["budget"][str(b)] = {k: mean_std([r[k] for r in use]) for k in ["top1", "top10", "raw"]}

    for s, subset in sorted(by_split.items(), key=lambda x: str(x[0])):
        spwr = [r for r in subset if r["method"] == "lora_steer_spwr"]
        use = spwr or subset
        out["split"][str(s)] = {k: mean_std([r[k] for r in use]) for k in ["top1", "top10", "raw"]}

    # Rank / exposure
    for r in [x for x in rows if x["suite"] == "paper_rank_exposure_hf"]:
        pass
    rank_rows = [r for r in rows if r["suite"] == "paper_rank_exposure_hf"]
    by_rank = defaultdict(list)
    by_k = defaultdict(list)
    for r in rank_rows:
        if r.get("proxy_rank") is not None and (r.get("top_k") in (None, 50) or "rank" in r["name"]):
            by_rank[r["proxy_rank"]].append(r)
        if r.get("top_k") is not None:
            by_k[r["top_k"]].append(r)
        # name-based fallback
        for token in r["name"].split("-"):
            if token.startswith("r") and token[1:].isdigit():
                by_rank[int(token[1:])].append(r)
            if token.startswith("k") and token[1:].isdigit():
                by_k[int(token[1:])].append(r)
            if token == "full":
                by_k["full"].append(r)
    for rk, subset in sorted(by_rank.items(), key=lambda x: (isinstance(x[0], str), x[0])):
        out["rank"][str(rk)] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}
    for kk, subset in sorted(by_k.items(), key=lambda x: (isinstance(x[0], str), x[0])):
        out["exposure"][str(kk)] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}

    # Cross base
    for r in [x for x in rows if x["suite"] == "paper_cross_base_hf"]:
        key = r["proxy_base"] or r["name"]
        out["cross"].setdefault(key, []).append(r)
    cross_agg = {}
    for key, subset in out["cross"].items():
        cross_agg[key] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}
        # keep attack T10 for diag
        cross_agg[key]["names"] = sorted({r["name"] for r in subset})
    out["cross"] = cross_agg

    # Network
    for name, subset in sorted(group("paper_network_hf", lambda r: r["name"]).items()):
        out["network"][name] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw", "time"]}

    # Negative / init / decoding / prompt / delta
    for suite, dest in [
        ("paper_negative_hf", "negative"),
        ("paper_init_hf", "init"),
        ("paper_decoding_robustness_hf", "decoding"),
        ("paper_prompt_robustness_hf", "prompt_robust"),
        ("paper_delta_calibration_hf", "delta_cal"),
    ]:
        for name, subset in sorted(group(suite, lambda r: r["name"]).items()):
            out[dest][name] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}

    # Optional suites if present
    for suite, dest in [
        ("paper_hosted_optional_hf", "hosted"),
        ("paper_scale_optional_hf", "scale"),
        ("paper_dp_optional_hf", "dp"),
    ]:
        for name, subset in sorted(group(suite, lambda r: r["name"]).items()):
            out["optional"][dest][name] = {
                k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]
            }

    # Sample task metrics dumps for debugging
    out["_samples"] = {
        "real_task_examples": [
            {"name": r["name"], "task_key": r["task_key"], "task": r["task"], "task_full": r["task_full"]}
            for r in rows
            if r["suite"].startswith("paper_real") and r["seed"] == 42
        ][:12],
        "budget_names": sorted({r["name"] for r in budget_rows}),
        "rank_names": sorted({r["name"] for r in rank_rows}),
        "cross_names": sorted({r["name"] for r in rows if r["suite"] == "paper_cross_base_hf"}),
        "bead_names": sorted({(r["name"], r["defense"]) for r in rows if r["suite"] == "paper_bead_hf"}),
        "locked_runs": [
            {"name": r["name"], "method": r["method"], "seed": r["seed"], "run": r["run"], "has_per_prompt": r["has_per_prompt"]}
            for r in rows
            if r["suite"] == "paper_locked_hf"
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"wrote {args.out} rows={len(rows)}")
    print("suite_status", json.dumps(out["suite_status"], indent=2))
    print("real", {k: (v.get("task_key"), v.get("task")) for k, v in out["real"].items()})
    print("budget keys", list(out["budget"]))
    print("split keys", list(out["split"]))
    print("rank", list(out["rank"]))
    print("exposure", list(out["exposure"]))
    print("cross", list(out["cross"]))
    print("bead full", out["bead"].get("full"))
    print("optional", {k: list(v) for k, v in out["optional"].items()})


if __name__ == "__main__":
    main()
