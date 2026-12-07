from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from lorasteer.models.interfaces import LanguageModelBackend


@dataclass
class MetricSummary:
    mean: dict[str, float]
    per_prompt: pd.DataFrame


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)


def _overlap_at_k(victim_ids: Sequence[int], proxy_ids: Sequence[int], k: int) -> float:
    """Set overlap |V[:k] ∩ P[:k]| / |V[:k]| (victim-normalized)."""
    left = set(list(victim_ids)[:k])
    right = set(list(proxy_ids)[:k])
    return len(left & right) / float(max(len(left), 1))


def _multi_topk_overlap_fields(
    victim_top: torch.Tensor,
    proxy_top: torch.Tensor,
    row: int,
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Emit top{k}_overlap for each k (and top1 alias consistency)."""
    v = victim_top[row].tolist()
    p = proxy_top[row].tolist()
    out: dict[str, float] = {}
    for k in ks:
        kk = min(int(k), len(v), len(p))
        if kk <= 0:
            continue
        out[f"top{k}_overlap"] = _overlap_at_k(v, p, kk)
    return out


def evaluate_backends(
    victim: LanguageModelBackend,
    proxy: LanguageModelBackend,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    top_k: int = 10,
    base: LanguageModelBackend | None = None,
    proxy_logit_scale: float = 1.0,
) -> MetricSummary:
    records: list[dict[str, Any]] = []
    scale = float(proxy_logit_scale)
    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        victim_logits = victim.next_token_logits(victim.encode(batch_prompts), no_grad=True).float().cpu()
        proxy_logits = proxy.next_token_logits(proxy.encode(batch_prompts), no_grad=True).float().cpu()
        if scale != 1.0:
            proxy_logits = proxy_logits * scale
        if victim_logits.shape[-1] != proxy_logits.shape[-1]:
            raise ValueError("Full-distribution metrics require aligned vocabularies")
        victim_probs = torch.softmax(victim_logits, dim=-1)
        proxy_probs = torch.softmax(proxy_logits, dim=-1)
        victim_log_probs = torch.log_softmax(victim_logits, dim=-1)
        proxy_log_probs = torch.log_softmax(proxy_logits, dim=-1)
        victim_top = torch.topk(victim_logits, k=min(max(top_k, 10), victim_logits.shape[-1]), dim=-1).indices
        proxy_top = torch.topk(proxy_logits, k=min(max(top_k, 10), proxy_logits.shape[-1]), dim=-1).indices
        victim_winner = victim_top[:, 0]
        proxy_winner = proxy_top[:, 0]
        victim_centered = victim_logits - victim_logits.mean(dim=-1, keepdim=True)
        proxy_centered = proxy_logits - proxy_logits.mean(dim=-1, keepdim=True)
        raw_mse = (victim_logits - proxy_logits).pow(2).mean(dim=-1)
        centered_mse = (victim_centered - proxy_centered).pow(2).mean(dim=-1)
        kl = (victim_probs * (victim_log_probs - proxy_log_probs)).sum(dim=-1)
        entropy_gap = (_entropy(proxy_probs) - _entropy(victim_probs)).abs()
        norm_ratio = proxy_centered.norm(dim=-1) / victim_centered.norm(dim=-1).clamp_min(1e-12)
        nll = -proxy_log_probs.gather(1, victim_winner.unsqueeze(1)).squeeze(1)
        base_dist = None
        proxy_dist = None
        if base is not None:
            base_logits = base.next_token_logits(base.encode(batch_prompts), no_grad=True).float().cpu()
            base_dist = (victim_centered - (base_logits - base_logits.mean(dim=-1, keepdim=True))).pow(2).mean(dim=-1)
            proxy_dist = centered_mse
        for row, prompt in enumerate(batch_prompts):
            item = {
                "prompt_id": start + row,
                "prompt": prompt,
                "top1": float(victim_winner[row] == proxy_winner[row]),
                "raw_mse": float(raw_mse[row]),
                "centered_mse": float(centered_mse[row]),
                "kl": float(kl[row]),
                "entropy_gap": float(entropy_gap[row]),
                "score_norm_ratio": float(norm_ratio[row]),
                "top1_nll": float(nll[row]),
            }
            item.update(_multi_topk_overlap_fields(victim_top, proxy_top, row, ks=(1, 3, 5, 10)))
            # Keep legacy alias used by tables / DONE guard.
            item["top10_overlap"] = item.get("top10_overlap", item.get(f"top{top_k}_overlap", 0.0))
            if base_dist is not None and proxy_dist is not None:
                item["private_gap_closure_centered_mse"] = float(
                    1.0 - proxy_dist[row] / base_dist[row].clamp_min(1e-12)
                )
            records.append(item)
    frame = pd.DataFrame.from_records(records)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["prompt_id"], errors="ignore")
    mean = {column: float(numeric[column].mean()) for column in numeric.columns}
    return MetricSummary(mean=mean, per_prompt=frame)


def topk_overlap_from_ids(victim_ids: Sequence[int], proxy_ids: Sequence[int], k: int) -> float:
    left = set(list(victim_ids)[:k])
    right = set(list(proxy_ids)[:k])
    return len(left & right) / max(1, k)


def evaluate_cross_tokenizers(
    victim: LanguageModelBackend,
    proxy: LanguageModelBackend,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    top_k: int = 10,
    candidate_k: int = 50,
) -> MetricSummary:
    records: list[dict[str, Any]] = []
    mapping_cache: dict[int, int | None] = {}

    def map_token(token_id: int) -> int | None:
        if token_id in mapping_cache:
            return mapping_cache[token_id]
        text = victim.tokenizer.decode([token_id])
        mapped = proxy.tokenizer.encode(text, add_special_tokens=False)
        result = int(mapped[0]) if len(mapped) == 1 else None
        mapping_cache[token_id] = result
        return result

    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        victim_logits = victim.next_token_logits(victim.encode(batch_prompts), no_grad=True).float().cpu()
        proxy_logits = proxy.next_token_logits(proxy.encode(batch_prompts), no_grad=True).float().cpu()
        victim_values, victim_ids = torch.topk(victim_logits, k=min(candidate_k, victim_logits.shape[-1]), dim=-1)
        proxy_values, proxy_ids = torch.topk(proxy_logits, k=min(candidate_k, proxy_logits.shape[-1]), dim=-1)
        for row, prompt in enumerate(batch_prompts):
            mapped_ids: list[int] = []
            mapped_scores: list[float] = []
            for token_id, score in zip(victim_ids[row].tolist(), victim_values[row].tolist(), strict=True):
                mapped = map_token(int(token_id))
                if mapped is not None:
                    mapped_ids.append(mapped)
                    mapped_scores.append(float(score))
            victim_top = mapped_ids[:top_k]
            proxy_top = proxy_ids[row, :top_k].tolist()
            top1 = float(bool(victim_top) and victim_top[0] == proxy_top[0])
            overlap = len(set(victim_top) & set(proxy_top)) / max(1, top_k)
            common = mapped_ids[: min(len(mapped_ids), candidate_k)]
            if common:
                v = torch.tensor(mapped_scores[: len(common)], dtype=torch.float32)
                p = proxy_logits[row, torch.tensor(common, dtype=torch.long)]
                mse = float((v - p).pow(2).mean())
            else:
                mse = float("nan")
            records.append(
                {
                    "prompt_id": start + row,
                    "prompt": prompt,
                    "top1": top1,
                    f"top{top_k}_overlap": overlap,
                    "raw_mse": mse,
                    "mapped_support": len(common),
                }
            )
    frame = pd.DataFrame.from_records(records)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["prompt_id"], errors="ignore")
    mean = {column: float(numeric[column].mean()) for column in numeric.columns}
    return MetricSummary(mean=mean, per_prompt=frame)


def dual_fuse_weights(artifact: dict[str, Any]) -> tuple[float, float, float]:
    """Normalized (head, mid, tail) mixture weights stored in a DSF artifact."""
    expert_states = artifact.get("expert_states", {})
    mid_state = expert_states.get("mid")
    rho = float(artifact.get("rho", 0.5))
    wh = float(artifact.get("w_head", -1.0))
    wm = float(artifact.get("w_mid", 0.0))
    wt = float(artifact.get("w_tail", -1.0))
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
        return 1.0, 0.0, 0.0
    return wh / s, wm / s, wt / s


def dual_fuse_probs(
    proxy: LanguageModelBackend,
    batch: Sequence[str],
    artifact: dict[str, Any],
    *,
    top_k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocabulary DSF output distribution for ``batch`` (CPU) and per-row rho.

    Leaves the head expert loaded on ``proxy``.
    """
    from lorasteer.attacks.spwr_pf_losses import mix_probs, safe_rho, safe_rho_top1, safe_rho_topk

    expert_states = artifact.get("expert_states", {})
    head_state = expert_states.get("head")
    mid_state = expert_states.get("mid")
    tail_state = expert_states.get("tail")
    if head_state is None or tail_state is None:
        raise ValueError("dual_fuse artifact missing head/tail expert_states")
    wh, wm, wt = dual_fuse_weights(artifact)
    rho = float(artifact.get("rho", 0.5))
    fuse_mode = str(artifact.get("fuse_mode", "fixed")).lower()
    gamma = float(artifact.get("safe_gamma", 0.05))

    encoded = proxy.encode(list(batch))
    proxy.load_adapter_state_dict(tail_state)
    p_tail = torch.softmax(proxy.next_token_logits(encoded, no_grad=True).float().cpu(), dim=-1)
    p_mid = None
    if mid_state is not None and wm > 0.0:
        proxy.load_adapter_state_dict(mid_state)
        p_mid = torch.softmax(proxy.next_token_logits(encoded, no_grad=True).float().cpu(), dim=-1)
    proxy.load_adapter_state_dict(head_state)
    p_head = torch.softmax(proxy.next_token_logits(encoded, no_grad=True).float().cpu(), dim=-1)

    # Non-head challenger: mid+tail blend (or pure tail).
    if p_mid is not None and (wm + wt) > 1e-12:
        q = (wm / (wm + wt)) * p_mid + (wt / (wm + wt)) * p_tail
        rho_cap = float(wm + wt)  # total mass off head
    else:
        q = p_tail
        rho_cap = float(wt) if wh + wt > 1e-12 else float(rho)

    if fuse_mode in {"safe_top1", "safe1"}:
        rho_row = safe_rho_top1(p_head, q, gamma_safe=gamma).clamp(max=rho_cap)
        p_out = mix_probs(p_head, q, rho_row)
    elif fuse_mode in {"safe_topk", "safe_t10"}:
        rho_row = safe_rho_topk(p_head, q, k=top_k, gamma_safe=gamma).clamp(max=rho_cap)
        p_out = mix_probs(p_head, q, rho_row)
    elif fuse_mode in {"safe", "safe_min"}:
        rho_row = safe_rho(p_head, q, k=top_k, gamma_safe=gamma).clamp(max=rho_cap)
        p_out = mix_probs(p_head, q, rho_row)
    else:
        # Fixed convex combination.
        p_out = wh * p_head + wt * p_tail
        if p_mid is not None and wm > 0.0:
            p_out = p_out + wm * p_mid
        rho_row = torch.full((len(batch),), rho_cap, dtype=p_head.dtype)
    return p_out, rho_row


def evaluate_dual_fuse(
    victim: LanguageModelBackend,
    proxy: LanguageModelBackend,
    prompts: Sequence[str],
    artifact: dict[str, Any],
    *,
    batch_size: int = 16,
    top_k: int = 10,
    base: LanguageModelBackend | None = None,
) -> MetricSummary:
    """Evaluate fixed/safe fusion of head (+ optional mid) + tail specialists."""
    from lorasteer.attacks.spwr_pf_losses import mix_probs, safe_rho, safe_rho_top1, safe_rho_topk

    del base  # unused; kept for API symmetry with other evaluators
    head_state = artifact.get("expert_states", {}).get("head")
    wh, wm, wt = dual_fuse_weights(artifact)

    records: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        batch = list(prompts[start : start + batch_size])
        victim_logits = victim.next_token_logits(victim.encode(batch), no_grad=True).float().cpu()
        p_out, rho_row = dual_fuse_probs(proxy, batch, artifact, top_k=top_k)

        victim_probs = torch.softmax(victim_logits, dim=-1)
        proxy_log_probs = p_out.clamp_min(1e-12).log()
        victim_log_probs = torch.log_softmax(victim_logits, dim=-1)
        shift = victim_logits.mean(dim=-1, keepdim=True) - proxy_log_probs.mean(dim=-1, keepdim=True)
        proxy_logits = proxy_log_probs + shift
        victim_top = torch.topk(victim_logits, k=min(max(top_k, 10), victim_logits.shape[-1]), dim=-1).indices
        proxy_top = torch.topk(p_out, k=min(max(top_k, 10), p_out.shape[-1]), dim=-1).indices
        victim_winner = victim_top[:, 0]
        proxy_winner = proxy_top[:, 0]
        victim_centered = victim_logits - victim_logits.mean(dim=-1, keepdim=True)
        proxy_centered = proxy_logits - proxy_logits.mean(dim=-1, keepdim=True)
        raw_mse = (victim_logits - proxy_logits).pow(2).mean(dim=-1)
        centered_mse = (victim_centered - proxy_centered).pow(2).mean(dim=-1)
        kl = (victim_probs * (victim_log_probs - proxy_log_probs)).sum(dim=-1)
        entropy_gap = (_entropy(p_out) - _entropy(victim_probs)).abs()
        norm_ratio = proxy_centered.norm(dim=-1) / victim_centered.norm(dim=-1).clamp_min(1e-12)
        nll = -proxy_log_probs.gather(1, victim_winner.unsqueeze(1)).squeeze(1)
        for row, prompt in enumerate(batch):
            item = {
                "prompt_id": start + row,
                "prompt": prompt,
                "top1": float(victim_winner[row] == proxy_winner[row]),
                "raw_mse": float(raw_mse[row]),
                "centered_mse": float(centered_mse[row]),
                "kl": float(kl[row]),
                "entropy_gap": float(entropy_gap[row]),
                "score_norm_ratio": float(norm_ratio[row]),
                "top1_nll": float(nll[row]),
                "dual_rho": float(rho_row[row]),
                "dual_w_head": float(wh),
                "dual_w_mid": float(wm),
                "dual_w_tail": float(wt),
            }
            item.update(_multi_topk_overlap_fields(victim_top, proxy_top, row, ks=(1, 3, 5, 10)))
            item["top10_overlap"] = item.get("top10_overlap", 0.0)
            records.append(item)

    proxy.load_adapter_state_dict(head_state)
    frame = pd.DataFrame.from_records(records)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["prompt_id"], errors="ignore")
    mean = {column: float(numeric[column].mean()) for column in numeric.columns}
    return MetricSummary(mean=mean, per_prompt=frame)


def evaluate_spwr_pf(
    victim: LanguageModelBackend,
    proxy: LanguageModelBackend,
    prompts: Sequence[str],
    artifact: dict[str, Any],
    *,
    batch_size: int = 16,
    top_k: int = 10,
    base: LanguageModelBackend | None = None,
) -> MetricSummary:
    """Evaluate Pareto-fusion ensemble routing using saved expert adapters."""
    import torch.nn.functional as F
    from lorasteer.attacks.spwr_pf_losses import (
        alt_challenger_consensus,
        gate_features_from_experts,
        mix_probs,
        predict_logistic,
        predict_multinomial,
        safe_rho,
    )

    expert_states = artifact.get("expert_states", {})
    names = list(artifact.get("expert_names", expert_states.keys()))
    betas = artifact.get("betas", {})
    ref = artifact.get("ref_name", names[0] if names else "")
    eta = artifact.get("eta", {})
    kappa = float(artifact.get("kappa", 0.0))
    gamma = float(artifact.get("gamma_safe", 0.05))
    repair_enabled = bool(artifact.get("repair_enabled", False)) and not bool(artifact.get("stopped_early", False))
    mode = str(artifact.get("mode", "full"))
    if mode == "safe_only":
        repair_enabled = False
    if mode == "oracle_diag" or artifact.get("stopped_early"):
        # Fall back to reference expert + temperature only.
        if ref in expert_states:
            proxy.load_adapter_state_dict(expert_states[ref])
        return evaluate_backends(
            victim, proxy, prompts, batch_size=batch_size, top_k=top_k, base=base,
            proxy_logit_scale=float(betas.get(ref, 1.0)),
        )

    gate_w = artifact.get("gate_w")
    gate_b = artifact.get("gate_b")
    gate_tau = float(artifact.get("gate_tau", 1.0))
    gate_mu = artifact.get("gate_mu")
    gate_std = artifact.get("gate_std")
    selector_names = list(artifact.get("selector_names", []))
    selector_W = artifact.get("selector_W")
    selector_b = artifact.get("selector_b")
    sel_conf = float(artifact.get("selector_confidence", 0.65))
    alpha_star = artifact.get("alpha_star", {})
    others = [n for n in names if n != ref]

    records: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        batch = list(prompts[start : start + batch_size])
        victim_logits = victim.next_token_logits(victim.encode(batch), no_grad=True).float().cpu()
        # Collect expert logits
        logits_by = []
        for name in names:
            proxy.load_adapter_state_dict(expert_states[name])
            z = proxy.next_token_logits(proxy.encode(batch), no_grad=True).float().cpu()
            logits_by.append(z)
        probs = [torch.softmax(z * float(betas.get(n, 1.0)), dim=-1) for z, n in zip(logits_by, names)]
        ref_i = names.index(ref)
        p_r = probs[ref_i]
        q = None
        for n, p in zip(names, probs):
            if n == ref:
                continue
            w = float(eta.get(n, 1.0 / max(len(others), 1)))
            q = w * p if q is None else q + w * p
        if q is None:
            q = p_r
        rho_safe = safe_rho(p_r, q, k=top_k, gamma_safe=gamma) * kappa
        p_safe = mix_probs(p_r, q, rho_safe)

        # Routing
        use_repair = torch.zeros(len(batch), dtype=torch.bool)
        p_out = p_safe.clone()
        if repair_enabled and gate_w is not None and gate_b is not None:
            feats = gate_features_from_experts(
                logits_by, ref_index=ref_i, k=top_k,
                betas=[float(betas.get(n, 1.0)) for n in names],
            )
            if gate_mu is not None and gate_std is not None:
                mu = torch.tensor(gate_mu)
                std = torch.tensor(gate_std).clamp_min(1e-6)
                feats = (feats - mu) / std
            scores = predict_logistic(feats, gate_w, gate_b)
            cand = scores >= gate_tau
            require_cons = bool(artifact.get("gate_require_consensus", False))
            if require_cons:
                cons = alt_challenger_consensus(
                    logits_by,
                    ref_index=ref_i,
                    betas=[float(betas.get(n, 1.0)) for n in names],
                    min_agree=int(artifact.get("gate_min_alt_agree", 2)),
                )
                cand = cand & cons
            if cand.any() and selector_W is not None and selector_names:
                from lorasteer.attacks.spwr_pf_losses import predict_multinomial
                dist = predict_multinomial(feats[cand], selector_W, selector_b)
                conf, cls = dist.max(dim=-1)
                ok = conf >= sel_conf
                # map back
                cand_idx = torch.where(cand)[0]
                for local, row in enumerate(cand_idx.tolist()):
                    if not bool(ok[local].item()):
                        continue
                    e_name = selector_names[int(cls[local].item())]
                    if e_name not in names:
                        continue
                    alpha = float(alpha_star.get(e_name, 1.0))
                    e_i = names.index(e_name)
                    p_out[row] = mix_probs(p_r[row:row+1], probs[e_i][row:row+1], alpha)[0]
                    use_repair[row] = True

        # Metrics from fused probs vs victim.
        # Align additive constant so log(p) lives in logit-comparable space:
        # raw_mse then equals centered log-space MSE (softmax-invariant), and is
        # commensurate with single-adapter centered_mse rather than exploding.
        victim_probs = torch.softmax(victim_logits, dim=-1)
        proxy_log_probs = p_out.clamp_min(1e-12).log()
        victim_log_probs = torch.log_softmax(victim_logits, dim=-1)
        shift = victim_logits.mean(dim=-1, keepdim=True) - proxy_log_probs.mean(dim=-1, keepdim=True)
        proxy_logits = proxy_log_probs + shift
        victim_top = torch.topk(victim_logits, k=min(max(top_k, 10), victim_logits.shape[-1]), dim=-1).indices
        proxy_top = torch.topk(p_out, k=min(max(top_k, 10), p_out.shape[-1]), dim=-1).indices
        victim_winner = victim_top[:, 0]
        proxy_winner = proxy_top[:, 0]
        victim_centered = victim_logits - victim_logits.mean(dim=-1, keepdim=True)
        proxy_centered = proxy_logits - proxy_logits.mean(dim=-1, keepdim=True)
        raw_mse = (victim_logits - proxy_logits).pow(2).mean(dim=-1)
        centered_mse = (victim_centered - proxy_centered).pow(2).mean(dim=-1)
        logprob_mse = (victim_log_probs - proxy_log_probs).pow(2).mean(dim=-1)
        kl = (victim_probs * (victim_log_probs - proxy_log_probs)).sum(dim=-1)
        entropy_gap = (_entropy(p_out) - _entropy(victim_probs)).abs()
        norm_ratio = proxy_centered.norm(dim=-1) / victim_centered.norm(dim=-1).clamp_min(1e-12)
        nll = -proxy_log_probs.gather(1, victim_winner.unsqueeze(1)).squeeze(1)
        for row, prompt in enumerate(batch):
            item = {
                "prompt_id": start + row,
                "prompt": prompt,
                "top1": float(victim_winner[row] == proxy_winner[row]),
                "raw_mse": float(raw_mse[row]),
                "centered_mse": float(centered_mse[row]),
                "logprob_mse": float(logprob_mse[row]),
                "kl": float(kl[row]),
                "entropy_gap": float(entropy_gap[row]),
                "score_norm_ratio": float(norm_ratio[row]),
                "top1_nll": float(nll[row]),
                "pf_repair": float(use_repair[row]),
                "pf_rho_safe": float(rho_safe[row]),
            }
            item.update(_multi_topk_overlap_fields(victim_top, proxy_top, row, ks=(1, 3, 5, 10)))
            item["top10_overlap"] = item.get("top10_overlap", 0.0)
            records.append(item)
    # restore reference adapter
    if ref in expert_states:
        proxy.load_adapter_state_dict(expert_states[ref])
    frame = pd.DataFrame.from_records(records)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["prompt_id"], errors="ignore")
    mean = {column: float(numeric[column].mean()) for column in numeric.columns}
    return MetricSummary(mean=mean, per_prompt=frame)


def evaluate_spwr_pf_tk(
    victim: LanguageModelBackend,
    proxy: LanguageModelBackend,
    prompts: Sequence[str],
    artifact: dict[str, Any],
    *,
    batch_size: int = 16,
    top_k: int = 10,
    base: LanguageModelBackend | None = None,
) -> MetricSummary:
    """Evaluate SPWR-PF-TK v2: safe fusion + token swap/winner + projection."""
    import torch.nn.functional as F
    from lorasteer.attacks.spwr_pf_losses import (
        mix_probs,
        predict_logistic,
        predict_multinomial,
        safe_rho,
    )
    from lorasteer.attacks.spwr_pf_tk_losses import (
        project_distribution,
        select_best_swap,
        swap_pair_features,
        token_membership_features,
        topk_ids,
        winner_features,
    )

    expert_states = artifact.get("expert_states", {})
    names = list(artifact.get("expert_names", expert_states.keys()))
    betas = artifact.get("betas", {})
    ref = artifact.get("ref_name", names[0] if names else "")
    eta = artifact.get("eta", {})
    kappa = float(artifact.get("kappa", 0.0))
    gamma = float(artifact.get("gamma_safe", 0.05))
    score_beta = float(artifact.get("score_beta", 1.0))
    candidate_m = int(artifact.get("candidate_m", 24))
    proj_support = int(artifact.get("projection_support", 48))
    swap_enabled = bool(artifact.get("swap_enabled", False))
    swap_mode = str(artifact.get("swap_mode", "classifier" if swap_enabled else "off"))
    winner_enabled = bool(artifact.get("winner_enabled", False))
    enable_proj = bool(artifact.get("enable_projection", True))
    others = [n for n in names if n != ref]

    mem_w, mem_b = artifact.get("mem_w"), artifact.get("mem_b")
    mem_mu = artifact.get("mem_mu")
    mem_std = artifact.get("mem_std")
    swap_W, swap_b = artifact.get("swap_W"), artifact.get("swap_b")
    swap_mu, swap_std = artifact.get("swap_mu"), artifact.get("swap_std")
    tau_plus = float(artifact.get("tau_plus", 1.0))
    tau_minus = float(artifact.get("tau_minus", 0.0))
    lambda_h = float(artifact.get("lambda_h", 2.0))
    lambda_b = float(artifact.get("lambda_b", 0.0))
    delta_swap = float(artifact.get("delta_swap", 0.0))
    pi_margin_min = float(artifact.get("pi_margin_min", 0.05))
    win_w, win_b = artifact.get("win_w"), artifact.get("win_b")
    win_mu, win_std = artifact.get("win_mu"), artifact.get("win_std")
    tau_win_in = float(artifact.get("tau_win_in", 1.0))
    tau_win_cross = float(artifact.get("tau_win_cross", 1.0))
    eps1 = float(artifact.get("eps1", 1e-4))
    epsk = float(artifact.get("epsk", 1e-4))
    tau_fast = float(artifact.get("tau_fast", 0.02))
    eps_proj = float(artifact.get("eps_proj", 0.05))
    protect_ranks = int(artifact.get("swap_protect_ranks", 5))
    pi_insert_min = float(artifact.get("pi_insert_min", 0.45))
    pi_remove_max = float(artifact.get("pi_remove_max", 0.55))
    preserve_ref_order = bool(artifact.get("preserve_ref_order", False))
    winner_allow_cross = bool(artifact.get("winner_allow_cross", False))
    winner_cross_pi_min = float(artifact.get("winner_cross_pi_min", 0.55))
    winner_cross_soft = bool(artifact.get("winner_cross_soft", False))
    winner_cross_alpha = float(artifact.get("winner_cross_alpha", 12.0))
    winner_cross_soft_floor = float(artifact.get("winner_cross_soft_floor", 0.20))
    j_max = max(1, int(artifact.get("j_max", 1)))

    records: list[dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        batch = list(prompts[start : start + batch_size])
        victim_logits = victim.next_token_logits(victim.encode(batch), no_grad=True).float().cpu()
        logits_by = []
        for name in names:
            proxy.load_adapter_state_dict(expert_states[name])
            z = proxy.next_token_logits(proxy.encode(batch), no_grad=True).float().cpu()
            logits_by.append(z * float(betas.get(name, 1.0)))
        ref_i = names.index(ref)
        probs = [torch.softmax(z, dim=-1) for z in logits_by]
        p_r = probs[ref_i]
        q = None
        for n, p in zip(names, probs):
            if n == ref:
                continue
            w = float(eta.get(n, 1.0 / max(len(others), 1)))
            q = w * p if q is None else q + w * p
        if q is None:
            q = p_r
        rho_safe = safe_rho(p_r, q, k=top_k, gamma_safe=gamma) * kappa
        p0 = mix_probs(p_r, q, rho_safe)
        p_out = p0.clone()
        path_codes = []
        swap_flags = []
        win_flags = []
        for row in range(len(batch)):
            zs = [z[row] for z in logits_by]
            s_r = list(topk_ids(zs[ref_i].unsqueeze(0), top_k)[0].tolist())
            s_star = list(s_r)
            a_r = s_r[0]
            did_swap = 0.0
            did_win = 0.0
            path = "safe"
            # membership / swap (up to j_max repairs)
            if swap_enabled and mem_w is not None:
                for _ in range(j_max):
                    u = set(s_star)
                    for z in zs:
                        u |= set(topk_ids(z.unsqueeze(0), candidate_m)[0].tolist())
                    toks = sorted(u)
                    feat_m = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=top_k)
                    mu = torch.tensor(mem_mu)
                    std = torch.tensor(mem_std).clamp_min(1e-6)
                    feat_n = (feat_m - mu) / std
                    pis = predict_logistic(feat_n, mem_w, mem_b)
                    fmap = {t: (f, float(p)) for t, f, p in zip(toks, feat_n, pis.tolist())}
                    removable = [x for idx, x in enumerate(s_star) if idx >= protect_ranks and x != a_r]
                    pick = None
                    if swap_mode == "pi_greedy" or swap_W is None:
                        best_m = -1e9
                        for j in sorted(u - set(s_star)):
                            if fmap[j][1] < pi_insert_min:
                                continue
                            for c in removable:
                                if fmap[c][1] > pi_remove_max:
                                    continue
                                m = fmap[j][1] - fmap[c][1]
                                if m < pi_margin_min:
                                    continue
                                if m > best_m:
                                    best_m = m
                                    pick = (j, c)
                    else:
                        smu = torch.tensor(swap_mu)
                        sstd = torch.tensor(swap_std).clamp_min(1e-6)
                        cands = []
                        log_p0 = p0[row].clamp_min(1e-12).log()
                        for j in sorted(u - set(s_star)):
                            if fmap[j][1] < pi_insert_min:
                                continue
                            for c in removable:
                                if fmap[c][1] > pi_remove_max:
                                    continue
                                chi = swap_pair_features(fmap[j][0], fmap[c][0], fmap[j][1], fmap[c][1])
                                dist = predict_multinomial(((chi - smu) / sstd).unsqueeze(0), swap_W, swap_b)[0]
                                cands.append((j, c, float(dist[2]), float(dist[0]), float(log_p0[j]), float(log_p0[c])))
                        pick = select_best_swap(
                            cands,
                            tau_plus=tau_plus,
                            tau_minus=tau_minus,
                            delta_swap=delta_swap,
                            lambda_h=lambda_h,
                            lambda_b=lambda_b,
                        )
                    if pick is None:
                        break
                    j, c = pick
                    s_star = [j if x == c else x for x in s_star]
                    if j not in s_star:
                        s_star.append(j)
                    # re-order by current p0 for stable removable ranks
                    s_star = sorted(set(s_star), key=lambda t: float(p0[row, t]), reverse=True)[:top_k]
                    did_swap = 1.0
            t_star = max(s_star, key=lambda t: float(p0[row, t]))
            soft_boost: tuple[int, float] | None = None
            if winner_enabled and win_w is not None and mem_w is not None:
                u = set(s_star)
                for z in zs:
                    u |= set(topk_ids(z.unsqueeze(0), candidate_m)[0].tolist())
                toks = sorted(u)
                feat_m = token_membership_features(zs, ref_index=ref_i, token_ids=toks, k=top_k)
                mu = torch.tensor(mem_mu)
                std = torch.tensor(mem_std).clamp_min(1e-6)
                pis = predict_logistic((feat_m - mu) / std, mem_w, mem_b).tolist()
                feat_w = winner_features(zs, ref_index=ref_i, token_ids=toks, membership_probs=pis, k=top_k)
                wmu = torch.tensor(win_mu)
                wstd = torch.tensor(win_std).clamp_min(1e-6)
                scores = predict_logistic((feat_w - wmu) / wstd, win_w, win_b)
                j = int(scores.argmax().item())
                hat = toks[j]
                conf = float(scores[j])
                if hat in s_star and conf >= tau_win_in:
                    t_star = hat
                    did_win = 1.0
                elif hat not in s_star and (did_swap > 0 or winner_allow_cross):
                    w_cross = 1.0 / (1.0 + math.exp(-winner_cross_alpha * (conf - tau_win_cross)))
                    pi_gate = winner_cross_pi_min * (0.5 + 0.5 * w_cross) if winner_cross_soft else winner_cross_pi_min
                    if float(pis[j]) < pi_gate:
                        pass
                    elif (not winner_cross_soft and conf >= tau_win_cross) or (
                        winner_cross_soft and w_cross >= 0.5
                    ):
                        protect = max(1, int(protect_ranks))
                        protected = set(s_star[:protect])
                        candidates = [x for x in s_star if x not in protected]
                        if not candidates:
                            candidates = list(s_star[1:]) or list(s_star)
                        drop = min(candidates, key=lambda t: float(zs[ref_i][t]))
                        s_star = [hat] + [x for x in s_star if x != drop and x != hat][: top_k - 1]
                        t_star = hat
                        did_win = 1.0
                    elif winner_cross_soft and w_cross >= winner_cross_soft_floor:
                        soft_boost = (hat, float(w_cross))
                        did_win = float(w_cross)
            if t_star not in s_star:
                t_star = max(s_star, key=lambda t: float(p0[row, t]))
            # Rank scaffold: keep Top-k set from ref/S*; only force winner to rank-1.
            if preserve_ref_order:
                ref_z = zs[ref_i]
                z_out = ref_z.clone()
                # Keep membership of s_star by boosting members above outsiders if needed.
                member = set(s_star)
                if member:
                    outside = [t for t in range(z_out.numel()) if t not in member]
                    if outside:
                        floor = float(min(float(ref_z[t]) for t in member))
                        # soft push: only outsiders currently above the weakest member
                        for t in outside:
                            if float(z_out[t]) >= floor:
                                z_out[t] = floor - 1e-3
                if soft_boost is not None:
                    hat_id, w_cross = soft_boost
                    # Soft promote outsider without hard set replacement.
                    floor = float(min(float(z_out[t]) for t in member)) if member else float(z_out.max())
                    z_out[hat_id] = floor + w_cross * (float(z_out.max()) - floor + 1.0)
                z_out[t_star] = float(z_out.max().item()) + 1.0
                p_out[row] = torch.softmax(z_out, dim=-1)
                path = "ref_order"
            elif enable_proj and (did_swap > 0 or did_win > 0 or set(s_star) != set(s_r) or t_star != a_r):
                support = list(topk_ids(p0[row].unsqueeze(0), proj_support)[0].tolist())
                p_row, path = project_distribution(
                    p0[row],
                    t_star=t_star,
                    s_star=s_star,
                    support_ids=support,
                    eps1=eps1,
                    epsk=epsk,
                    tau_fast=tau_fast,
                    eps_proj=eps_proj,
                )
                p_out[row] = p_row
            else:
                path = "safe"
            # rank-preserving temperature
            if score_beta != 1.0:
                p_out[row] = torch.softmax(p_out[row].clamp_min(1e-12).log() * score_beta, dim=-1)
            path_codes.append(path)
            swap_flags.append(did_swap)
            win_flags.append(did_win)

        victim_probs = torch.softmax(victim_logits, dim=-1)
        proxy_log_probs = p_out.clamp_min(1e-12).log()
        victim_log_probs = torch.log_softmax(victim_logits, dim=-1)
        shift = victim_logits.mean(dim=-1, keepdim=True) - proxy_log_probs.mean(dim=-1, keepdim=True)
        proxy_logits = proxy_log_probs + shift
        victim_top = torch.topk(victim_logits, k=min(max(top_k, 10), victim_logits.shape[-1]), dim=-1).indices
        proxy_top = torch.topk(p_out, k=min(max(top_k, 10), p_out.shape[-1]), dim=-1).indices
        victim_winner = victim_top[:, 0]
        proxy_winner = proxy_top[:, 0]
        victim_centered = victim_logits - victim_logits.mean(dim=-1, keepdim=True)
        proxy_centered = proxy_logits - proxy_logits.mean(dim=-1, keepdim=True)
        raw_mse = (victim_logits - proxy_logits).pow(2).mean(dim=-1)
        centered_mse = (victim_centered - proxy_centered).pow(2).mean(dim=-1)
        kl = (victim_probs * (victim_log_probs - proxy_log_probs)).sum(dim=-1)
        entropy_gap = (_entropy(p_out) - _entropy(victim_probs)).abs()
        norm_ratio = proxy_centered.norm(dim=-1) / victim_centered.norm(dim=-1).clamp_min(1e-12)
        nll = -proxy_log_probs.gather(1, victim_winner.unsqueeze(1)).squeeze(1)
        for row, prompt in enumerate(batch):
            item = {
                "prompt_id": start + row,
                "prompt": prompt,
                "top1": float(victim_winner[row] == proxy_winner[row]),
                "raw_mse": float(raw_mse[row]),
                "centered_mse": float(centered_mse[row]),
                "kl": float(kl[row]),
                "entropy_gap": float(entropy_gap[row]),
                "score_norm_ratio": float(norm_ratio[row]),
                "top1_nll": float(nll[row]),
                "tk_swap": float(swap_flags[row]),
                "tk_winner": float(win_flags[row]),
                "tk_proj_path": path_codes[row],
                "pf_rho_safe": float(rho_safe[row]),
            }
            item.update(_multi_topk_overlap_fields(victim_top, proxy_top, row, ks=(1, 3, 5, 10)))
            item["top10_overlap"] = item.get("top10_overlap", 0.0)
            records.append(item)
    if ref in expert_states:
        proxy.load_adapter_state_dict(expert_states[ref])
    frame = pd.DataFrame.from_records(records)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["prompt_id"], errors="ignore")
    mean = {column: float(numeric[column].mean()) for column in numeric.columns}
    # path rates
    if "tk_proj_path" in frame.columns:
        for path in ("none", "fast_patch", "dykstra", "fallback", "safe"):
            mean[f"tk_path_{path}"] = float((frame["tk_proj_path"] == path).mean())
    return MetricSummary(mean=mean, per_prompt=frame)
