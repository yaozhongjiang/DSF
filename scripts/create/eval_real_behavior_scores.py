#!/usr/bin/env python3
"""Score-label behavioral theft for real SST-2 adapters (DSF fused + plain).

DSF proxy_adapter/ alone is the head specialist. Correct DSF scoring uses
dual_fuse_artifact.pt (head/mid/tail fused probs), matching evaluate_dual_fuse.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import yaml

from lorasteer.data.task_io import load_task_records
from lorasteer.models.factory import build_backend


BASE = Path(os.environ.get("CREATE_BASE", f"/scratch/prj/inf_du/{os.environ['USER']}/lorasteer_ndss"))
OUT = Path(
    os.environ.get(
        "LORASTEER_BEHAVIOR_OUT",
        str(BASE / "tmp" / "p0_evidence" / "real_behavior_scores_dsf_sst2.json"),
    )
)


def _label_token_ids(tokenizer, labels: list[str]) -> dict[str, int]:
    mapping = {}
    for label in labels:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(" " + label, add_special_tokens=False)
        if not ids:
            raise ValueError(f"cannot tokenize label {label!r}")
        mapping[label] = int(ids[0])
    return mapping


def _resolve_snap() -> Path | None:
    snap = Path(
        os.environ.get(
            "LORASTEER_LLAMA7B_SNAP",
            str(BASE / "hf_cache/hub/models--NousResearch--Llama-2-7b-hf/snapshots"),
        )
    )
    if snap.is_dir() and not (snap / "config.json").exists():
        snaps = sorted(p for p in snap.iterdir() if p.is_dir())
        snap = snaps[0] if snaps else snap
    return snap if (snap / "config.json").exists() else None


@torch.no_grad()
def label_logprobs_from_logits(logits: torch.Tensor, label_ids: dict[str, int]) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1)
    cols = [label_ids[name] for name in sorted(label_ids)]
    return logp[:, cols].cpu()


@torch.no_grad()
def fused_label_logprobs(proxy, prompts: list[str], label_ids: dict[str, int], artifact: dict) -> torch.Tensor:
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
    if s <= 1e-12:
        wh, wm, wt = 1.0, 0.0, 0.0
    else:
        wh, wm, wt = wh / s, wm / s, wt / s

    proxy.load_adapter_state_dict(head_state)
    head_logits = proxy.next_token_logits(proxy.encode(prompts), no_grad=True).float().cpu()
    proxy.load_adapter_state_dict(tail_state)
    tail_logits = proxy.next_token_logits(proxy.encode(prompts), no_grad=True).float().cpu()
    p_out = wh * torch.softmax(head_logits, dim=-1) + wt * torch.softmax(tail_logits, dim=-1)
    if mid_state is not None and wm > 0.0:
        proxy.load_adapter_state_dict(mid_state)
        mid_logits = proxy.next_token_logits(proxy.encode(prompts), no_grad=True).float().cpu()
        p_out = p_out + wm * torch.softmax(mid_logits, dim=-1)
    proxy.load_adapter_state_dict(head_state)
    cols = [label_ids[n] for n in sorted(label_ids)]
    return p_out.clamp_min(1e-12).log()[:, cols]


def eval_run(run_dir: Path, victim_cfg: dict, labels: list[str], records: list[dict]) -> dict:
    cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    proxy_cfg = dict(cfg["model"]["proxy"])
    proxy_cfg["trainable"] = False
    proxy_cfg["gradient_checkpointing"] = False
    proxy_cfg["randomize_adapter"] = False
    adapter_path = run_dir / "proxy_adapter"
    proxy_cfg["adapter_path"] = str(adapter_path) if (adapter_path / "adapter_model.safetensors").exists() else None

    device = os.environ.get("LORASTEER_EVAL_DEVICE", "cuda:0")
    victim_cfg = dict(victim_cfg)
    victim_cfg["device"] = device
    proxy_cfg["device"] = device
    if "device_map" in victim_cfg:
        victim_cfg["device_map"] = {"": int(device.split(":")[-1]) if ":" in device else 0}

    snap = _resolve_snap()
    if snap is not None:
        proxy_cfg["model_name_or_path"] = str(snap)
        victim_cfg["model_name_or_path"] = str(snap)

    vap = Path(str(victim_cfg.get("adapter_path") or ""))
    if vap.as_posix() and not vap.is_absolute():
        victim_cfg["adapter_path"] = str((BASE / "repo" / vap).resolve())

    art_path = run_dir / "dual_fuse_artifact.pt"
    artifact = torch.load(art_path, map_location="cpu", weights_only=False) if art_path.exists() else None

    victim = build_backend(victim_cfg)
    victim.eval()
    proxy = build_backend(proxy_cfg)
    proxy.eval()

    label_ids = _label_token_ids(victim.tokenizer, labels)
    label_names = sorted(label_ids)
    prompts = [str(r["prompt"]) for r in records]
    gold = [str(r.get("label", r.get("reference", ""))).strip().lower() for r in records]

    bs = 4
    v_rows, p_rows = [], []
    mode = "dsf_fuse" if artifact and artifact.get("expert_states", {}).get("head") is not None else "single_adapter"
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        v_logits = victim.next_token_logits(victim.encode(batch), no_grad=True).float().cpu()
        v_rows.append(label_logprobs_from_logits(v_logits, label_ids))
        if mode == "dsf_fuse":
            p_rows.append(fused_label_logprobs(proxy, batch, label_ids, artifact))
        else:
            p_logits = proxy.next_token_logits(proxy.encode(batch), no_grad=True).float().cpu()
            p_rows.append(label_logprobs_from_logits(p_logits, label_ids))
    v = torch.cat(v_rows, dim=0)
    p = torch.cat(p_rows, dim=0)
    v_hat = [label_names[i] for i in v.argmax(dim=-1).tolist()]
    p_hat = [label_names[i] for i in p.argmax(dim=-1).tolist()]

    agree = sum(a == b for a, b in zip(v_hat, p_hat)) / max(1, len(v_hat))
    vac = sum(g == a for g, a in zip(gold, v_hat) if g) / max(1, sum(1 for g in gold if g))
    pac = sum(g == a for g, a in zip(gold, p_hat) if g) / max(1, sum(1 for g in gold if g))

    published = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    task = json.loads((run_dir / "task_metrics.json").read_text()) if (run_dir / "task_metrics.json").exists() else {}

    del victim, proxy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "run": str(run_dir),
        "score_mode": mode,
        "n": len(prompts),
        "labels": label_names,
        "label_token_ids": label_ids,
        "score_label_agreement": agree,
        "victim_label_accuracy": vac,
        "proxy_label_accuracy": pac,
        "published_top1": published.get("top1"),
        "published_top10": published.get("top10_overlap"),
        "published_victim_calls": published.get("victim_calls"),
        "generation_task_metrics": task,
        "kept_proxy_adapter": (adapter_path / "adapter_model.safetensors").exists(),
        "kept_dual_fuse_artifact": art_path.exists(),
    }


def _method_key(name: str) -> str:
    if "dsf" in name:
        return "dsf_actmid"
    if "spwr" in name:
        return "spwr"
    if "lora" in name:
        return "lora"
    return "other"


def main() -> None:
    t0 = time.time()
    repo = BASE / "repo"
    records = load_task_records(repo / "artifacts/tasks/sst2/task_eval.json")
    labels = sorted({str(r.get("label", r.get("reference"))).strip().lower() for r in records})
    victim_cfg = {
        "backend": "hf",
        "model_name_or_path": "NousResearch/Llama-2-7b-hf",
        "device": "cuda:0",
        "dtype": "float16",
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "trainable": False,
        "max_length": 256,
        "randomize_adapter": False,
        "adapter_path": str(repo / "artifacts/victims/sst2"),
        "load_in_4bit": True,
        "device_map": {"": 0},
        "gradient_checkpointing": False,
    }

    only_dsf = os.environ.get("LORASTEER_BEHAVIOR_ONLY_DSF", "1") == "1"
    roots = [BASE / "outputs_hf_real_dsf_sst2", BASE / "outputs_hf"]
    patterns = ["real-sst2-dsf-actmid-s*-*"]
    if not only_dsf:
        patterns += ["real-sst2-spwr-s*-*", "real-sst2-lora-s*-*"]

    runs: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            for run in sorted(root.glob(pat)):
                has_proxy = (run / "proxy_adapter" / "adapter_model.safetensors").exists()
                has_dual = (run / "dual_fuse_artifact.pt").exists()
                if not has_proxy and not has_dual:
                    continue
                if not (run / "DONE.json").exists() and not (run / "metrics.json").exists():
                    continue
                method = _method_key(run.name)
                seed = next((p for p in run.name.split("-") if p.startswith("s") and p[1:].isdigit()), "?")
                dedup = f"{method}-{seed}"
                if dedup in seen:
                    continue
                seen.add(dedup)
                runs.append(run)

    print(f"found {len(runs)} sst2 runs", flush=True)
    results = []
    for run in runs:
        print(f"=== {run.name} ===", flush=True)
        results.append(eval_run(run, victim_cfg, labels, records))
        print(json.dumps(results[-1], indent=2), flush=True)

    by: dict[str, list] = {}
    for r in results:
        by.setdefault(_method_key(Path(r["run"]).name), []).append(r)

    def mean(xs):
        return sum(xs) / max(1, len(xs))

    summary = {
        "elapsed_sec": time.time() - t0,
        "per_run": results,
        "by_method": {
            k: {
                "n": len(vs),
                "score_mode": vs[0].get("score_mode"),
                "score_label_agreement": mean([v["score_label_agreement"] for v in vs]),
                "proxy_label_accuracy": mean([v["proxy_label_accuracy"] for v in vs]),
                "victim_label_accuracy": mean([v["victim_label_accuracy"] for v in vs]),
                "published_top10": mean([float(v["published_top10"] or 0.0) for v in vs]),
                "generation_task_agreement": mean(
                    [float((v.get("generation_task_metrics") or {}).get("task_agreement", 0.0)) for v in vs]
                ),
            }
            for k, vs in by.items()
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))
    print("Wrote", OUT, flush=True)
    print(json.dumps(summary["by_method"], indent=2), flush=True)


if __name__ == "__main__":
    main()
