#!/usr/bin/env python3
"""Offline Base/Victim/Proxy PDA+PUR for PrivateAssetBench runs (incl. DSF fuse)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_runner import _score_label_triangle
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView


def load_fused_proxy_logprobs(proxy, prompts, label_ids, artifact, batch_size: int = 2):
    """Fused specialist label log-probs for DSF offline PUR/PDA."""
    expert_states = artifact.get("expert_states", {})
    head_state = expert_states["head"]
    mid_state = expert_states.get("mid")
    tail_state = expert_states["tail"]
    wh = float(artifact.get("w_head", -1.0))
    wm = float(artifact.get("w_mid", 0.0))
    wt = float(artifact.get("w_tail", -1.0))
    rho = float(artifact.get("rho", 0.5))
    if wh < 0.0 or wt < 0.0:
        if mid_state is not None and wm > 0.0:
            rem = max(0.0, 1.0 - wm)
            wh, wt = (1.0 - rho) * rem, rho * rem
        else:
            wh, wm, wt = (1.0 - rho), 0.0, rho
    if mid_state is None:
        wm = 0.0
    s = wh + wm + wt
    wh, wm, wt = (wh / s, wm / s, wt / s) if s > 1e-12 else (1.0, 0.0, 0.0)

    def _logits(state):
        proxy.load_adapter_state_dict(state)
        rows = []
        for start in range(0, len(prompts), batch_size):
            enc = proxy.encode(prompts[start : start + batch_size])
            rows.append(proxy.next_token_logits(enc, no_grad=True).float().cpu())
        return torch.cat(rows, dim=0)

    head = _logits(head_state)
    tail = _logits(tail_state)
    p_out = wh * torch.softmax(head, dim=-1) + wt * torch.softmax(tail, dim=-1)
    if mid_state is not None and wm > 0.0:
        mid = _logits(mid_state)
        p_out = p_out + wm * torch.softmax(mid, dim=-1)
    proxy.load_adapter_state_dict(head_state)
    cols = [label_ids[n] for n in sorted(label_ids)]
    return p_out.clamp_min(1e-12).log()[:, cols]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--victim-adapter", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    records = load_task_records(args.records)
    victim = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": args.model,
            "device": args.device,
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": False,
            "adapter_path": str(args.victim_adapter),
            "randomize_adapter": False,
            "max_length": 256,
        }
    )
    proxy = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": args.model,
            "device": args.device,
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": False,
            "adapter_path": str(args.run_dir / "proxy_adapter"),
            "randomize_adapter": False,
            "max_length": 256,
        }
    )
    metrics = _score_label_triangle(
        victim, proxy, AdapterDisabledView(victim), records, batch_size=args.batch_size
    )
    artifact_path = args.run_dir / "dual_fuse_artifact.pt"
    if artifact_path.exists():
        # Recompute proxy labels under fusion and override agreement metrics.
        from lorasteer.evaluation.task_runner import _label_names, _label_token_ids, _batch_label_preds
        from lorasteer.evaluation.task_metrics import agreement_rate, private_utility_recovery, boundary_flip_recovery
        from lorasteer.data.private_assets import collect_flip_pairs

        labels = _label_names(records)
        label_ids = _label_token_ids(victim.tokenizer, labels)
        prompts = [str(r["prompt"]) for r in records]
        artifact = torch.load(artifact_path, map_location="cpu")
        logp = load_fused_proxy_logprobs(proxy, prompts, label_ids, artifact, batch_size=args.batch_size)
        names = sorted(label_ids)
        p_hat = [names[i] for i in logp.argmax(dim=-1).tolist()]
        v_hat = _batch_label_preds(victim, prompts, label_ids, args.batch_size)
        b_hat = _batch_label_preds(AdapterDisabledView(victim), prompts, label_ids, args.batch_size)
        pda = agreement_rate(v_hat, p_hat)
        base_victim = agreement_rate(v_hat, b_hat)
        metrics.update(
            {
                "pda_fused": pda,
                "pur_fused": private_utility_recovery(pda, base_victim),
                "agreement_proxy_victim_fused": pda,
                "agreement_base_victim": base_victim,
            }
        )
        pairs = [(p.left_index, p.right_index) for p in collect_flip_pairs(records)]
        if pairs:
            metrics["ppbr_fused"] = boundary_flip_recovery(v_hat, p_hat, pairs)

    out = args.run_dir / "private_asset_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
