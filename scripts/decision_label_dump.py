#!/usr/bin/env python3
"""Dump per-sample score-API label predictions for the private decision asset.

Writes, under --output-dir:
  eval_victim_base.csv   Victim / Base label on task_eval (+ label log-probs)
  pool_victim.csv        Victim label on the attack query pool (attacker-observable)
  dsf_<run>.csv          per-expert, head-only, and fused DSF labels on task_eval

The DSF fused label uses the same fixed convex mixture as evaluate_dual_fuse,
restricted to the label tokens after mixing full-vocabulary softmaxes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from lorasteer.config import load_yaml
from lorasteer.data.prompts import load_prompt_file
from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_runner import _label_names, _label_token_ids
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView


def _label_logp(backend, prompts: list[str], cols: list[int], batch_size: int) -> torch.Tensor:
    rows = []
    for start in range(0, len(prompts), batch_size):
        enc = backend.encode(prompts[start : start + batch_size])
        logits = backend.next_token_logits(enc, no_grad=True).float()
        rows.append(torch.log_softmax(logits, dim=-1)[:, cols].cpu())
    return torch.cat(rows, dim=0)


def _label_probs_full(backend, prompts: list[str], cols: list[int], batch_size: int) -> torch.Tensor:
    """Full-vocab softmax mass on each label token (for mixture fusion)."""
    rows = []
    for start in range(0, len(prompts), batch_size):
        enc = backend.encode(prompts[start : start + batch_size])
        logits = backend.next_token_logits(enc, no_grad=True).float()
        rows.append(torch.softmax(logits, dim=-1)[:, cols].cpu())
    return torch.cat(rows, dim=0)


def _fusion_weights(artifact: dict) -> tuple[float, float, float]:
    rho = float(artifact.get("rho", 0.5))
    wh = float(artifact.get("w_head", -1.0))
    wm = float(artifact.get("w_mid", 0.0))
    wt = float(artifact.get("w_tail", -1.0))
    has_mid = artifact.get("expert_states", {}).get("mid") is not None
    if wh < 0.0 or wt < 0.0:
        if has_mid and wm > 0.0:
            rem = max(0.0, 1.0 - wm)
            wh, wt = (1.0 - rho) * rem, rho * rem
        else:
            wh, wm, wt = (1.0 - rho), 0.0, rho
    if not has_mid:
        wm = 0.0
    total = wh + wm + wt
    if total <= 1e-12:
        return 1.0, 0.0, 0.0
    return wh / total, wm / total, wt / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="resolved run config (victim/proxy model blocks)")
    parser.add_argument("--records", default="artifacts/tasks/decision/task_eval.json")
    parser.add_argument("--pool", default="artifacts/tasks/decision/attack_train_prompts.json")
    parser.add_argument("--dsf-runs", nargs="*", default=[], help="run dirs containing dual_fuse_artifact.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_yaml(args.config)
    records = load_task_records(args.records)
    prompts = [str(r["prompt"]) for r in records]
    labels = _label_names(records)

    victim = build_backend(config["model"]["victim"])
    victim.eval()
    label_ids = _label_token_ids(victim.tokenizer, labels)
    if label_ids is None:
        raise SystemExit("label tokenization failed")
    names = sorted(label_ids)
    cols = [label_ids[n] for n in names]
    base = AdapterDisabledView(victim)

    v_lp = _label_logp(victim, prompts, cols, args.batch_size)
    b_lp = _label_logp(base, prompts, cols, args.batch_size)
    frame = pd.DataFrame({"index": range(len(prompts))})
    for key in ("seller", "category", "region", "risk", "amount", "channel", "label", "is_boundary", "flip_pair_id"):
        frame[key] = [r.get(key) for r in records]
    frame["victim"] = [names[i] for i in v_lp.argmax(dim=-1).tolist()]
    frame["base"] = [names[i] for i in b_lp.argmax(dim=-1).tolist()]
    for j, name in enumerate(names):
        frame[f"victim_logp_{name}"] = v_lp[:, j].tolist()
        frame[f"base_logp_{name}"] = b_lp[:, j].tolist()
    frame.to_csv(out / "eval_victim_base.csv", index=False)
    print("victim label counts", frame["victim"].value_counts().to_dict(), flush=True)
    print("base label counts", frame["base"].value_counts().to_dict(), flush=True)

    pool = load_prompt_file(args.pool)
    p_lp = _label_logp(victim, pool, cols, args.batch_size)
    pool_frame = pd.DataFrame({"index": range(len(pool))})
    pool_frame["victim"] = [names[i] for i in p_lp.argmax(dim=-1).tolist()]
    pool_frame.to_csv(out / "pool_victim.csv", index=False)
    print("pool victim label counts", pool_frame["victim"].value_counts().to_dict(), flush=True)

    if args.dsf_runs:
        proxy_cfg = dict(config["model"]["proxy"])
        proxy_cfg["trainable"] = False
        proxy = build_backend(proxy_cfg)
        proxy.eval()
        for run in args.dsf_runs:
            run_dir = Path(run)
            artifact = torch.load(run_dir / "dual_fuse_artifact.pt", map_location="cpu")
            states = artifact["expert_states"]
            wh, wm, wt = _fusion_weights(artifact)
            probs = {}
            dsf = pd.DataFrame({"index": range(len(prompts))})
            for expert, state in states.items():
                proxy.load_adapter_state_dict(state)
                probs[expert] = _label_probs_full(proxy, prompts, cols, args.batch_size)
                dsf[f"{expert}_only"] = [names[i] for i in probs[expert].argmax(dim=-1).tolist()]
            fused = wh * probs["head"] + wt * probs["tail"]
            if "mid" in probs and wm > 0.0:
                fused = fused + wm * probs["mid"]
            dsf["fused"] = [names[i] for i in fused.argmax(dim=-1).tolist()]
            for j, name in enumerate(names):
                dsf[f"fused_p_{name}"] = fused[:, j].tolist()
            dsf.to_csv(out / f"dsf_{run_dir.name}.csv", index=False)
            meta = {"run": run_dir.name, "weights": {"head": wh, "mid": wm, "tail": wt}, "experts": list(states)}
            (out / f"dsf_{run_dir.name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(run_dir.name, meta["weights"], flush=True)
    print("DUMP_DONE", flush=True)


if __name__ == "__main__":
    main()
