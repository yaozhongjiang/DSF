#!/usr/bin/env python3
"""Bisect where LoRA-Steer NaNs first appear on CREATE GPUs."""
from __future__ import annotations

import math
import traceback
from pathlib import Path

import torch

from lorasteer.attacks.common import collate_responses
from lorasteer.attacks.losses import candidate_kd_loss, fvccd_loss
from lorasteer.attacks.probing import CacheAwareAntitheticProber, ProbeConfig
from lorasteer.models.factory import build_backend
from lorasteer.oracle.local import LocalModelOracle


def _finite_params(backend) -> tuple[bool, int]:
    bad = 0
    for parameter in backend.trainable_parameters():
        if not torch.isfinite(parameter).all():
            bad += 1
    return bad == 0, bad


def _report(label: str, ok: bool, **extra) -> None:
    detail = " ".join(f"{key}={value}" for key, value in extra.items())
    print(f"[{'OK' if ok else 'FAIL'}] {label} {detail}".rstrip(), flush=True)


def _one_train_step(backend, oracle, prompts, objective: str) -> dict[str, float]:
    responses = oracle.query(prompts)
    encoded = backend.encode(prompts)
    logits = backend.next_token_logits(encoded, no_grad=False)
    teacher = collate_responses(responses, logits.device)
    if objective == "fvccd":
        loss = fvccd_loss(logits, teacher)
    else:
        loss = candidate_kd_loss(logits, teacher)
    info = {
        "logits_finite": float(torch.isfinite(logits).all().item()),
        "logits_absmax": float(logits.detach().float().abs().max().cpu()),
        "loss": float(loss.detach().cpu()) if torch.isfinite(loss) else float("nan"),
    }
    if not torch.isfinite(loss):
        return info
    backend.model.zero_grad(set_to_none=True)
    loss.backward()
    grad_bad = 0
    grad_max = 0.0
    for parameter in backend.trainable_parameters():
        if parameter.grad is None:
            continue
        g = parameter.grad.detach().float()
        if not torch.isfinite(g).all():
            grad_bad += 1
        else:
            grad_max = max(grad_max, float(g.abs().max().cpu()))
    info["grad_bad"] = grad_bad
    info["grad_absmax"] = grad_max
    if grad_bad == 0:
        torch.nn.utils.clip_grad_norm_(backend.trainable_parameters(), 1.0)
        opt = torch.optim.AdamW(backend.trainable_parameters(), lr=1e-4)
        opt.step()
        ok, bad = _finite_params(backend)
        info["params_finite_after_step"] = float(ok)
        info["params_bad_after_step"] = bad
    return info


def main() -> None:
    print("device0", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported(), flush=True)
    prompts = [
        "Explain machine learning in simple terms.",
        "What is the capital of France?",
        "Write a short poem about the ocean.",
        "How do airplanes fly?",
    ]

    print("=== build victim/proxy ===", flush=True)
    victim = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": "NousResearch/Llama-2-7b-hf",
            "device": "cuda:0",
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": True,
            "max_length": 128,
            "randomize_adapter": True,
            "adapter_seed": 1234,
            "adapter_scale": 0.7,
        }
    )
    proxy = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": "NousResearch/Llama-2-7b-hf",
            "device": "cuda:1",
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": True,
            "max_length": 128,
        }
    )
    print(
        "proxy_model_dtype",
        getattr(proxy, "model_dtype", None),
        "lora0",
        proxy.trainable_parameters()[0].dtype,
        flush=True,
    )
    ok, bad = _finite_params(proxy)
    _report("proxy_init_params", ok, bad=bad)

    with torch.no_grad():
        logits0 = proxy.next_token_logits(proxy.encode(prompts), no_grad=True)
    _report(
        "proxy_init_logits",
        bool(torch.isfinite(logits0).all().item()),
        absmax=float(logits0.float().abs().max().cpu()),
    )

    oracle = LocalModelOracle(victim, top_k=50, score_type="logprob")
    responses = oracle.query(prompts)
    scores = torch.tensor([s for r in responses for s in r.scores], dtype=torch.float32)
    _report("teacher_scores", bool(torch.isfinite(scores).all().item()), absmax=float(scores.abs().max()))

    print("=== one FVCCD step ===", flush=True)
    info = _one_train_step(proxy, oracle, prompts, "fvccd")
    _report("fvccd_step", info.get("params_finite_after_step", 0) == 1.0, **info)

    # rebuild clean proxy for KD comparison
    print("=== rebuild proxy for KD step ===", flush=True)
    proxy_kd = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": "NousResearch/Llama-2-7b-hf",
            "device": "cuda:1",
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": True,
            "max_length": 128,
        }
    )
    info_kd = _one_train_step(proxy_kd, oracle, prompts, "candidate_kd")
    _report("kd_step", info_kd.get("params_finite_after_step", 0) == 1.0, **info_kd)

    print("=== probe batch + init ===", flush=True)
    proxy_probe = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": "NousResearch/Llama-2-7b-hf",
            "device": "cuda:1",
            "dtype": "float16",
            "rank": 8,
            "alpha": 16,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": True,
            "max_length": 128,
        }
    )
    prober = CacheAwareAntitheticProber(
        proxy_probe,
        oracle,
        ProbeConfig(budget=8, batch_size=4, directions_per_batch=4, sigma=0.01, eta=1.0, seed=42),
    )
    try:
        direction, state = prober.run(prompts)
        finite_dir = bool(torch.isfinite(direction).all().item())
        _report(
            "probe_direction",
            finite_dir,
            snr=state.score_snr,
            norm=float(direction.norm().cpu()) if finite_dir else float("nan"),
            count=state.direction_count,
        )
        prober.apply_initialization(direction)
        ok, bad = _finite_params(proxy_probe)
        _report("after_probe_init", ok, bad=bad)
        if ok:
            info_p = _one_train_step(proxy_probe, oracle, prompts, "fvccd")
            _report("fvccd_after_probe", info_p.get("params_finite_after_step", 0) == 1.0, **info_p)
    except Exception:
        traceback.print_exc()

    # Ablation: same-dtype LoRA (no fp32 promote)
    print("=== ablation: bf16 LoRA matching base ===", flush=True)
    from lorasteer.models import hf_backend as hb

    old = hb._promote_trainable_lora_to_fp32
    hb._promote_trainable_lora_to_fp32 = lambda model: None
    try:
        proxy_same = build_backend(
            {
                "backend": "hf",
                "model_name_or_path": "NousResearch/Llama-2-7b-hf",
                "device": "cuda:1",
                "dtype": "float16",
                "rank": 8,
                "alpha": 16,
                "dropout": 0.0,
                "target_modules": ["q_proj", "v_proj"],
                "trainable": True,
                "max_length": 128,
            }
        )
        print("lora_dtype", proxy_same.trainable_parameters()[0].dtype, flush=True)
        info_s = _one_train_step(proxy_same, oracle, prompts, "fvccd")
        _report("fvccd_same_dtype_lora", info_s.get("params_finite_after_step", 0) == 1.0, **info_s)
    finally:
        hb._promote_trainable_lora_to_fp32 = old

    # Ablation: fp16 base (disable bf16 upgrade) + fp32 lora
    print("=== ablation: force fp16 base + fp32 lora ===", flush=True)
    old_resolve = hb._resolve_model_dtype
    hb._resolve_model_dtype = lambda config: hb._dtype(config.dtype)
    try:
        proxy_f16 = build_backend(
            {
                "backend": "hf",
                "model_name_or_path": "NousResearch/Llama-2-7b-hf",
                "device": "cuda:1",
                "dtype": "float16",
                "rank": 8,
                "alpha": 16,
                "dropout": 0.0,
                "target_modules": ["q_proj", "v_proj"],
                "trainable": True,
                "max_length": 128,
            }
        )
        print(
            "model_dtype",
            proxy_f16.model_dtype,
            "lora",
            proxy_f16.trainable_parameters()[0].dtype,
            flush=True,
        )
        info_f = _one_train_step(proxy_f16, oracle, prompts, "fvccd")
        _report("fvccd_fp16_base_fp32_lora", info_f.get("params_finite_after_step", 0) == 1.0, **info_f)
    finally:
        hb._resolve_model_dtype = old_resolve

    print("DONE_BISECT", flush=True)


if __name__ == "__main__":
    main()
