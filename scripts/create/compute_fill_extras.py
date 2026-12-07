#!/usr/bin/env python3
"""Compute remaining paper fill values from CREATE outputs (CPU-side)."""
from __future__ import annotations

import os

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from lorasteer.config import config_hash, load_yaml
from lorasteer.evaluation.statistics import compare_metric_frames


def mean_std(vals):
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and not math.isnan(float(v))]
    if not clean:
        return None
    mu = sum(clean) / len(clean)
    sd = st.pstdev(clean) if len(clean) > 1 else 0.0
    return [mu, sd, len(clean)]


def resolve_run(root: Path, idx: int):
    cfg = load_yaml(root / "expanded_configs" / f"run-{idx:04d}.yaml")
    name = str(cfg.get("name"))
    seed = int(cfg.get("seed", 42))
    digest = config_hash(cfg)
    run_id = str(cfg.get("run_id", f"{name}-s{seed}-{digest}"))
    return cfg, root / run_id, run_id


def main() -> None:
    root = Path(os.environ.get("LORASTEER_SCRATCH", "outputs"))
    man = json.loads((root / "array_manifest.json").read_text())
    out = {}

    # ---- locked paired SPWR vs KD+pairwise (pool prompts across seeds) ----
    locked = [item for item in man if "paper_locked_hf" in item["suite"]]
    by_method_seed = {}
    for item in locked:
        cfg, run, rid = resolve_run(root, item["index"])
        method = cfg["attack"]["method"]
        seed = int(cfg.get("seed", 42))
        csv_path = run / "per_prompt_metrics.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df["seed"] = seed
        df["prompt_uid"] = df["prompt_id"].astype(str) + f"::s{seed}"
        by_method_seed[(method, seed)] = df

    # Prefer prompt_uid merge across matched seeds then concatenate
    metrics = ["top1", "top10_overlap", "centered_mse", "kl"]
    paired_frames = []
    for seed in sorted({s for (_, s) in by_method_seed}):
        left = by_method_seed.get(("lora_steer_spwr", seed))
        right = by_method_seed.get(("kd_pairwise", seed))
        if left is None or right is None:
            continue
        # align on prompt_id within seed
        merged = left.merge(right, on="prompt_id", suffixes=("_spwr", "_kd"))
        paired_frames.append(merged)
    if paired_frames:
        allm = pd.concat(paired_frames, ignore_index=True)
        # Build fake frames for compare_metric_frames
        left = allm[["prompt_id"] + [f"{m}_spwr" for m in metrics]].copy()
        right = allm[["prompt_id"] + [f"{m}_kd" for m in metrics]].copy()
        left = left.rename(columns={f"{m}_spwr": m for m in metrics})
        # unique prompt ids across seeds: make unique
        left["prompt_id"] = [f"{p}::{i}" for i, p in enumerate(left["prompt_id"])]
        right["prompt_id"] = left["prompt_id"]
        right = right.rename(columns={f"{m}_kd": m for m in metrics})
        result = compare_metric_frames(left, right, metrics, seed=1234)
        out["paired_locked_spwr_vs_kd"] = result.to_dict(orient="records")
        print("PAIRED")
        print(result.to_string(index=False))

    # ---- rank / exposure from resolved yaml ----
    rank_buckets = defaultdict(list)
    exp_buckets = defaultdict(list)
    for item in man:
        if "paper_rank_exposure_hf" not in item["suite"]:
            continue
        cfg, run, rid = resolve_run(root, item["index"])
        if not (run / "metrics.json").exists():
            continue
        m = json.loads((run / "metrics.json").read_text())
        # resolved may be in run dir
        resolved = run / "config.resolved.yaml"
        if resolved.exists():
            full = yaml.safe_load(resolved.read_text())
        else:
            full = cfg
        proxy = (full.get("model") or {}).get("proxy") or {}
        rank = proxy.get("rank") or proxy.get("lora_rank")
        top_k = (full.get("oracle") or {}).get("top_k")
        row = {
            "top1": m.get("top1"),
            "top10": m.get("top10_overlap"),
            "raw": m.get("raw_mse"),
            "rank": rank,
            "top_k": top_k,
            "name": full.get("name"),
            "seed": full.get("seed"),
        }
        # Heuristic split: matrix either varies rank or top_k
        # If rank is not default 8 and top_k==50 -> rank study; else exposure
        default_rank = 8
        default_k = 50
        if rank is not None and top_k in (None, default_k) and rank != default_rank:
            rank_buckets[int(rank)].append(row)
        elif top_k is not None and (rank in (None, default_rank) or top_k != default_k):
            exp_buckets[int(top_k)].append(row)
        elif rank == default_rank and top_k == default_k:
            # belongs to both as baseline point
            rank_buckets[int(rank)].append(row)
            exp_buckets[int(top_k)].append(row)
        else:
            if rank is not None:
                rank_buckets[int(rank)].append(row)
            if top_k is not None:
                exp_buckets[int(top_k)].append(row)

    out["rank"] = {
        str(k): {metric: mean_std([r[metric] for r in rows]) for metric in ["top1", "top10", "raw"]}
        for k, rows in sorted(rank_buckets.items())
    }
    out["exposure"] = {
        str(k): {metric: mean_std([r[metric] for r in rows]) for metric in ["top1", "top10", "raw"]}
        for k, rows in sorted(exp_buckets.items(), key=lambda x: (x[0] < 0, x[0]))
    }
    print("RANK", json.dumps(out["rank"], indent=2))
    print("EXPOSURE", json.dumps(out["exposure"], indent=2))

    # ---- inspect one metrics for utility-like keys ----
    sample_keys = set()
    for item in man[:5]:
        _, run, _ = resolve_run(root, item["index"])
        mp = run / "metrics.json"
        if mp.exists():
            sample_keys |= set(json.loads(mp.read_text()))
    # look at bead/static specifically
    for item in man:
        if "paper_bead_hf" in item["suite"] or "paper_static" in item["suite"]:
            _, run, _ = resolve_run(root, item["index"])
            mp = run / "metrics.json"
            if mp.exists():
                sample_keys |= set(json.loads(mp.read_text()))
            # list extra json files
            extras = [p.name for p in run.glob("*.json")]
            out.setdefault("_bead_files_sample", extras)
            break
    out["metric_keys_union_sample"] = sorted(sample_keys)

    # ---- cross-family attack T10 from same_* names ----
    cross = {}
    for item in man:
        if "paper_cross_base_hf" not in item["suite"]:
            continue
        cfg, run, rid = resolve_run(root, item["index"])
        if not (run / "metrics.json").exists():
            continue
        m = json.loads((run / "metrics.json").read_text())
        name = cfg.get("name")
        cross.setdefault(name, []).append(m)
    out["cross_by_name"] = {
        name: {
            "top1": mean_std([m.get("top1") for m in rows]),
            "top10": mean_std([m.get("top10_overlap") for m in rows]),
            "raw": mean_std([m.get("raw_mse") for m in rows]),
        }
        for name, rows in cross.items()
    }
    print("CROSS", json.dumps(out["cross_by_name"], indent=2))

    # ---- budget/split confirmation ----
    budget = defaultdict(list)
    split = defaultdict(list)
    for item in man:
        if "paper_budget_split_hf" not in item["suite"]:
            continue
        cfg, run, rid = resolve_run(root, item["index"])
        if not (run / "metrics.json").exists():
            continue
        m = json.loads((run / "metrics.json").read_text())
        total = cfg["attack"]["total_budget"]
        fit_frac = cfg["attack"].get("fit_fraction")
        seed = cfg.get("seed")
        # split ablation only seed 42 with budget 2000 and fit_fraction override
        if fit_frac is not None and float(fit_frac) != 0.75 and int(seed) == 42 and int(total) == 2000:
            split[float(fit_frac)].append(m)
        elif fit_frac is None or float(fit_frac) == 0.75:
            # default split rows for budget table (3 seeds)
            if fit_frac is None or abs(float(fit_frac) - 0.75) < 1e-9:
                budget[int(total)].append(m)
        # also include explicit 0.75 in split
        if fit_frac is not None and int(total) == 2000 and int(seed) == 42:
            split[float(fit_frac)].append(m)

    out["budget"] = {
        str(k): {
            "top1": mean_std([m.get("top1") for m in rows]),
            "top10": mean_std([m.get("top10_overlap") for m in rows]),
            "raw": mean_std([m.get("raw_mse") for m in rows]),
        }
        for k, rows in sorted(budget.items())
    }
    # dedupe split lists (0.75 may double)
    split2 = {}
    for k, rows in split.items():
        # unique by object id already; just mean
        split2[k] = rows
    out["split"] = {
        str(k): {
            "top1": mean_std([m.get("top1") for m in rows]),
            "top10": mean_std([m.get("top10_overlap") for m in rows]),
            "raw": mean_std([m.get("raw_mse") for m in rows]),
            "n": len(rows),
        }
        for k, rows in sorted(split2.items())
    }
    print("BUDGET", json.dumps(out["budget"], indent=2))
    print("SPLIT", json.dumps(out["split"], indent=2))

    # network names
    net = defaultdict(list)
    for item in man:
        if "paper_network_hf" not in item["suite"]:
            continue
        cfg, run, rid = resolve_run(root, item["index"])
        if not (run / "metrics.json").exists():
            continue
        m = json.loads((run / "metrics.json").read_text())
        net[cfg.get("name")].append({"m": m, "cfg": cfg})
    out["network"] = {}
    for name, rows in net.items():
        out["network"][name] = {
            "top1": mean_std([r["m"].get("top1") for r in rows]),
            "top10": mean_std([r["m"].get("top10_overlap") for r in rows]),
            "raw": mean_std([r["m"].get("raw_mse") for r in rows]),
            "time": mean_std([r["m"].get("attack_seconds") for r in rows]),
            "n": len(rows),
            "network_cfg": (rows[0]["cfg"].get("network") if rows else None),
        }
    print("NETWORK names", list(out["network"]))

    Path("/tmp/paper_fill_extra.json").write_text(json.dumps(out, indent=2, default=str))
    print("wrote /tmp/paper_fill_extra.json")


if __name__ == "__main__":
    main()
