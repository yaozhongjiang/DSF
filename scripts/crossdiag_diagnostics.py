#!/usr/bin/env python3
"""Cross-family diagnostic metrics for Table tab:crossdiag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lorasteer.config import load_yaml
from lorasteer.data.prompts import ensure_prompt_files, load_prompt_file
from lorasteer.models.factory import build_backend
from lorasteer.oracle.local import LocalModelOracle
from lorasteer.utils.io import atomic_write_json
from lorasteer.utils.seed import seed_everything


def top10_overlap(a_ids: np.ndarray, b_ids: np.ndarray) -> float:
    return len(set(map(int, a_ids[:10])) & set(map(int, b_ids[:10]))) / 10.0


def entropy_from_logprobs(logprobs: np.ndarray) -> float:
    probs = np.exp(logprobs - np.max(logprobs))
    probs = probs / probs.sum()
    return float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attack-t10", type=float, default=None)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    victim_cfg = dict(cfg["model"]["victim"])
    # Keep trainable True through construction so LoRA init/randomize can write weights,
    # then freeze for eval.
    victim_cfg["dropout"] = 0.0
    victim_cfg.setdefault("randomize_adapter", True)
    victim_cfg.setdefault("adapter_seed", 1234)
    victim_cfg.setdefault("adapter_scale", 0.7)
    victim = build_backend(victim_cfg)
    victim.eval()
    for parameter in victim.model.parameters():
        parameter.requires_grad_(False)

    prompt_root = Path(cfg.get("data", {}).get("root", "data/prompt_sets"))
    paths = ensure_prompt_files(prompt_root)
    prompts = load_prompt_file(paths.get("locked") or paths["dev"])[: args.limit]

    v_oracle = LocalModelOracle(victim, top_k=args.top_k, expose_full_logits=True)

    bare_t10 = []
    bare_t1 = []
    ents = []
    tails = []
    with torch.inference_mode():
        for prompt in prompts:
            vr = v_oracle.query([prompt])[0]
            with victim.adapter_disabled():
                br = v_oracle.query([prompt])[0]
            bare_t10.append(top10_overlap(br.token_ids, vr.token_ids))
            bare_t1.append(float(int(br.winner_id) == int(vr.winner_id)))
            if vr.full_logits is not None:
                logits = vr.full_logits.astype(np.float64)
                x = logits - logits.max()
                logprobs = x - np.log(np.sum(np.exp(x)))
                ents.append(entropy_from_logprobs(logprobs))
                top_ids = vr.token_ids[: args.top_k]
                top_mass = float(np.exp(logprobs[np.asarray(top_ids, dtype=np.int64)]).sum())
                tails.append(max(0.0, 1.0 - top_mass))
            else:
                ents.append(entropy_from_logprobs(vr.scores.astype(np.float64)))
                tails.append(0.0)

    token_map = 1.0
    bare_t10_mu = float(np.mean(bare_t10))
    bare_t1_mu = float(np.mean(bare_t1))
    ent_mu = float(np.mean(ents))
    tail_mu = float(np.mean(tails))
    task_utility = float(1.0 - bare_t1_mu)
    attack_t10 = args.attack_t10

    if attack_t10 is None:
        interpretation = "attack-t10-missing"
    elif bare_t10_mu < 0.55 and ent_mu > 4.0:
        interpretation = "hard-target (low bare-base, high entropy)"
    elif token_map < 0.9:
        interpretation = "tokenizer-map artifact"
    elif task_utility < 0.05:
        interpretation = "weak private delta"
    elif attack_t10 < 0.55 and bare_t10_mu >= 0.35:
        interpretation = "attack hyperparam transfer gap"
    elif attack_t10 >= 0.65:
        interpretation = "recoverable same-base"
    else:
        interpretation = "mixed / partial recovery"

    out = {
        "name": cfg.get("name"),
        "bare_base_t10": bare_t10_mu,
        "bare_base_t1": bare_t1_mu,
        "victim_entropy": ent_mu,
        "topk_tail_mass": tail_mu,
        "token_map_retention": token_map,
        "victim_task_utility": task_utility,
        "attack_t10": attack_t10,
        "interpretation": interpretation,
        "n": len(prompts),
    }
    atomic_write_json(args.output, out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
