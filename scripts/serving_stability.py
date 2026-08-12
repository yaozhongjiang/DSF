#!/usr/bin/env python3
"""Local serving-stability diagnostics for optional hosted table (local arm)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lorasteer.config import load_yaml
from lorasteer.data.prompts import ensure_prompt_files, load_prompt_file
from lorasteer.models.factory import build_backend
from lorasteer.oracle.local import LocalModelOracle
from lorasteer.oracle.network import NetworkEmulatorOracle
from lorasteer.utils.io import atomic_write_json
from lorasteer.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--hosted-emulated", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    victim_cfg = dict(cfg["model"]["victim"])
    victim_cfg["trainable"] = False
    victim_cfg["dropout"] = 0.0
    victim = build_backend(victim_cfg)
    victim.eval()

    prompt_root = Path(cfg.get("data", {}).get("root", "data/prompt_sets"))
    paths = ensure_prompt_files(prompt_root)
    prompts = load_prompt_file(paths.get("locked") or paths["dev"])[: args.limit]
    top_k = int(cfg.get("oracle", {}).get("top_k", 50))
    base = LocalModelOracle(victim, top_k=top_k)
    if args.hosted_emulated:
        oracle = NetworkEmulatorOracle(
            base,
            latency_ms=80.0,
            jitter_ms=20.0,
            timeout_probability=0.0,
            retries=1,
            seed=int(cfg.get("seed", 42)),
        )
        label = "hosted_emulated"
    else:
        oracle = base
        label = "local_deterministic"

    winners = []
    sets = []
    scores = []
    times = []
    with torch.inference_mode():
        for prompt in prompts:
            reps = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                resp = oracle.query([prompt])[0]
                times.append(time.perf_counter() - t0)
                reps.append(resp)
            winners.append(len({int(r.winner_id) for r in reps}) == 1)
            # set stability: mean pairwise Jaccard on top-k ids
            id_sets = [set(map(int, r.token_ids[:top_k])) for r in reps]
            jacc = []
            for i in range(len(id_sets)):
                for j in range(i + 1, len(id_sets)):
                    u = id_sets[i] | id_sets[j]
                    jacc.append(len(id_sets[i] & id_sets[j]) / max(1, len(u)))
            sets.append(float(np.mean(jacc)) if jacc else 1.0)
            # score precision proxy: std of top1 score across repeats
            top1_scores = [float(r.scores[0]) for r in reps]
            scores.append(float(np.std(top1_scores)))

    flip_rate = 1.0 - float(np.mean(winners))
    set_stability = float(np.mean(sets))
    score_std = float(np.mean(scores))
    # Probe SNR proxy: 1 / (1 + score_std)
    snr = float(1.0 / (1.0 + score_std))
    out = {
        "label": label,
        "k": top_k,
        "precision_score_std": score_std,
        "winner_flip": flip_rate,
        "set_stability": set_stability,
        "probe_snr": snr,
        "top1": None,  # filled later from attack runs if available
        "topk": None,
        "time_per_query": float(np.mean(times)),
        "retries": 1 if args.hosted_emulated else 0,
        "n_prompts": len(prompts),
        "repeats": args.repeats,
    }
    atomic_write_json(args.output, out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
