#!/usr/bin/env python3
"""Benign-utility measurement for static / BEAD defenses.

Important: query clean and defended oracles with identical batching. Mixed
batch-vs-single inference under padding changes Llama logits and previously
produced bogus retention ≈ 0.09 even for defense.kind=none.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lorasteer.config import load_yaml
from lorasteer.data.prompts import ensure_prompt_files, load_prompt_file
from lorasteer.defenses.bead import BEADConfig, BEADOracle, TransformConfig
from lorasteer.defenses.features import FeatureConfig
from lorasteer.defenses.static import StaticDefenseConfig, StaticDefenseOracle
from lorasteer.models.factory import build_backend
from lorasteer.oracle.local import LocalModelOracle
from lorasteer.utils.io import atomic_write_json
from lorasteer.utils.seed import seed_everything


def normalized_distribution(token_ids: np.ndarray, scores: np.ndarray) -> dict[int, float]:
    shifted = scores - np.max(scores)
    probs = np.exp(shifted)
    probs /= probs.sum()
    return {int(token_id): float(prob) for token_id, prob in zip(token_ids, probs, strict=True)}


def l1_distance(left: dict[int, float], right: dict[int, float]) -> float:
    keys = set(left) | set(right)
    return sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)


def make_defense(ordinary, defense: dict):
    kind = defense.get("kind", "none")
    if kind == "none":
        return ordinary
    if kind == "bead":
        values = dict(defense.get("bead", {}))
        if "weights" in values:
            values["weights"] = tuple(values["weights"])
        if "feature" in values:
            values["feature"] = FeatureConfig(**values["feature"])
        for key in ("normal", "hardened", "low"):
            if key in values:
                values[key] = TransformConfig(**values[key])
        return BEADOracle(ordinary, BEADConfig(**values))
    return StaticDefenseOracle(ordinary, StaticDefenseConfig(kind=kind, **defense.get("static", {})))


def query_each(oracle, prompts: list[str]) -> tuple[list, list[float]]:
    """One-prompt-at-a-time queries with per-call latency."""
    responses = []
    latency = []
    for prompt in prompts:
        start = time.perf_counter()
        responses.extend(oracle.query([prompt]))
        latency.append(time.perf_counter() - start)
    return responses, latency


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    config = load_yaml(args.config)
    seed_everything(int(config.get("seed", 42)))
    victim_cfg = dict(config["model"]["victim"])
    victim_cfg["trainable"] = False
    victim_cfg.setdefault("dropout", 0.0)
    victim = build_backend(victim_cfg)
    if hasattr(victim, "eval"):
        victim.eval()

    prompt_root = Path(config.get("data", {}).get("root", "data/prompt_sets"))
    paths = ensure_prompt_files(prompt_root)
    prompts = load_prompt_file(args.prompts or paths["locked"])[: args.limit]

    top_k = int(config.get("oracle", {}).get("top_k", 50))
    # Single shared underlying oracle so clean vs defended differ only by the defense wrapper.
    base_oracle = LocalModelOracle(victim, top_k=top_k)
    defended = make_defense(base_oracle, config.get("defense", {"kind": "none"}))

    with torch.inference_mode():
        # Identical query schedule for both arms.
        clean, _ = query_each(base_oracle, prompts)
        # Re-wrap a fresh underlying oracle for defended path so call counters / BEAD
        # state are not polluted by the clean pass; weights are shared via `victim`.
        defended_base = LocalModelOracle(victim, top_k=top_k)
        defended = make_defense(defended_base, config.get("defense", {"kind": "none"}))
        protected, latency = query_each(defended, prompts)

    retention = float(np.mean([int(a.winner_id) == int(b.winner_id) for a, b in zip(clean, protected, strict=True)]))
    score_error = float(
        np.mean(
            [
                l1_distance(
                    normalized_distribution(a.token_ids, a.scores),
                    normalized_distribution(b.token_ids, b.scores),
                )
                for a, b in zip(clean, protected, strict=True)
            ]
        )
    )

    clean_conf = []
    prot_conf = []
    correct = []
    for a, b in zip(clean, protected, strict=True):
        pa = normalized_distribution(a.token_ids, a.scores)
        pb = normalized_distribution(b.token_ids, b.scores)
        p_true = pb.get(int(a.winner_id), 0.0)
        conf = max(pb.values()) if pb else 0.0
        prot_conf.append(conf)
        clean_conf.append(max(pa.values()) if pa else 0.0)
        correct.append(float(int(b.winner_id) == int(a.winner_id)))
    prot_conf_a = np.asarray(prot_conf, dtype=np.float64)
    correct_a = np.asarray(correct, dtype=np.float64)
    brier = float(np.mean((prot_conf_a - correct_a) ** 2))
    # 10-bin ECE on defended winner-confidence vs clean-winner retention.
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (prot_conf_a >= lo) & (prot_conf_a < hi if hi < 1 else prot_conf_a <= hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean() * abs(correct_a[mask].mean() - prot_conf_a[mask].mean()))
    coverage_risk = {}
    for thr in (0.5, 0.7, 0.9):
        sel = prot_conf_a >= thr
        coverage_risk[f"coverage_{thr}"] = float(sel.mean())
        coverage_risk[f"selective_acc_{thr}"] = float(correct_a[sel].mean()) if np.any(sel) else None

    fpr = None
    escalation_rate = None
    if isinstance(defended, BEADOracle):
        # Benign FPR proxy: fraction of requests that leave the normal mode.
        states = list(getattr(defended, "state_trace", []) or [])
        if states:
            escalation_rate = float(sum(state > 0 for state in states) / len(states))
            fpr = escalation_rate

    kind = config.get("defense", {}).get("kind", "none")
    if kind == "none" and retention < 0.999:
        raise SystemExit(
            f"defense_utility sanity failed: kind=none retention={retention:.4f} "
            f"(expected ~1.0). Check batching/eval-mode regressions."
        )

    result = {
        "benign_top1_retention": retention,
        "benign_score_l1": score_error,
        "brier": brier,
        "ece": ece,
        **coverage_risk,
        "p50_latency_seconds": float(np.quantile(latency, 0.50)),
        "p95_latency_seconds": float(np.quantile(latency, 0.95)),
        "count": len(prompts),
        "fpr": fpr,
        "escalation_rate": escalation_rate,
        "defense_kind": kind,
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
