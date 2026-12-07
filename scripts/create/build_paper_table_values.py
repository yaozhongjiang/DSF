#!/usr/bin/env python3
"""Build paper_table_values.json from CREATE outputs_hf (exact run_id match)."""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

from lorasteer.config import config_hash, load_yaml


def mean_std(vals: list) -> list[float] | None:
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
    for item in man:
        idx = int(item["index"])
        cfg_path = cfg_dir / f"run-{idx:04d}.yaml"
        if not cfg_path.exists():
            continue
        cfg = load_yaml(cfg_path)
        digest = config_hash(cfg)
        name = str(cfg.get("name"))
        seed = int(cfg.get("seed", 42))
        run_id = str(cfg.get("run_id", f"{name}-s{seed}-{digest}"))
        run = root / run_id
        if not run.exists() or not (run / "DONE.json").exists() or not (run / "metrics.json").exists():
            continue
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        # skip NaN-polluted runs (top1==0 and top10~0.016 signature or raw nan)
        raw = metrics.get("raw_mse")
        top1 = metrics.get("top1")
        top10 = metrics.get("top10_overlap")
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            continue
        if top1 == 0.0 and isinstance(top10, float) and top10 < 0.05:
            continue
        # skip collapsed eval-only resumes (attack finished in <2s)
        attack_seconds = metrics.get("attack_seconds")
        if isinstance(attack_seconds, (int, float)) and attack_seconds < 2.0:
            continue
        attack = cfg.get("attack", {})
        defense = cfg.get("defense", {})
        task_metric = None
        task_path = run / "task_metrics.json"
        if task_path.exists():
            task_obj = json.loads(task_path.read_text(encoding="utf-8"))
            for key in (
                "agreement",
                "agree",
                "accuracy",
                "rouge_l",
                "rougeL",
                "refusal_replace",
                "refusal_repl",
                "task_score",
            ):
                if key in task_obj and isinstance(task_obj[key], (int, float)):
                    task_metric = float(task_obj[key])
                    break
            if task_metric is None:
                # take first numeric leaf
                for v in task_obj.values():
                    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                        task_metric = float(v)
                        break
        rows.append(
            {
                "suite": str(item["suite"]).split("/")[-1].replace(".yaml", ""),
                "name": name,
                "method": attack.get("method"),
                "probe": attack.get("probe_budget"),
                "defense": defense.get("kind", "none"),
                "top1": metrics.get("top1"),
                "top10": metrics.get("top10_overlap"),
                "raw": metrics.get("raw_mse"),
                "cmse": metrics.get("centered_mse"),
                "kl": metrics.get("kl"),
                "ent": metrics.get("entropy_gap"),
                "norm": metrics.get("score_norm_ratio"),
                "nll": metrics.get("top1_nll"),
                "time": metrics.get("attack_seconds"),
                "task": task_metric,
            }
        )

    def group(suite: str, key_fn):
        buckets: dict = {}
        for row in rows:
            if row["suite"] != suite:
                continue
            key = key_fn(row)
            buckets.setdefault(key, []).append(row)
        return buckets

    out = {"n_rows": len(rows), "probe_budget": {}, "locked": {}, "core": {}, "static": {}, "bead": {}, "real": {}}
    for probe, subset in sorted(group("paper_probe_budget_hf", lambda r: r["probe"]).items(), key=lambda x: (x[0] is None, x[0])):
        out["probe_budget"][str(probe)] = {
            "top1": mean_std([r["top1"] for r in subset]),
            "top10": mean_std([r["top10"] for r in subset]),
            "raw": mean_std([r["raw"] for r in subset]),
            "time": mean_std([r["time"] for r in subset]),
        }
    for method, subset in sorted(group("paper_locked_hf", lambda r: r["method"]).items()):
        out["locked"][method] = {
            k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw", "cmse", "kl", "ent", "norm", "nll"]
        }
    for method, subset in sorted(group("paper_core_hf", lambda r: r["method"]).items()):
        out["core"][method] = {k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw"]}
    for defense, subset in sorted(group("paper_static_defenses_hf", lambda r: r["defense"]).items()):
        # prefer SPWR attack only for matched table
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
    # default bead matrix first block is 3 seeds without averaging override - approximate by all lorasteer-spwr
    out["bead"]["full"] = {k: mean_std([r[k] for r in bead]) for k in ["top1", "top10", "raw"]}

    # Real-adapter suites: aggregate by run name (includes SPWR + plain LoRA).
    real_suites = {"paper_real_adapters_hf", "paper_real_plain_lora_hf"}
    real_buckets: dict = {}
    for row in rows:
        if row["suite"] not in real_suites:
            continue
        real_buckets.setdefault(row["name"], []).append(row)
    for name, subset in sorted(real_buckets.items()):
        out["real"][name] = {
            k: mean_std([r[k] for r in subset]) for k in ["top1", "top10", "raw", "cmse", "kl"]
        }
        # optional task-level metric mean if present on rows
        task_vals = [r.get("task") for r in subset if r.get("task") is not None]
        out["real"][name]["task"] = mean_std(task_vals) if task_vals else None
        out["real"][name]["n"] = len(subset)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out} rows={len(rows)} real={list(out['real'])}")


if __name__ == "__main__":
    main()
