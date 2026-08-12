"""SPWR-v2 loss primitives (multi-negative, censoring, margin, SKL)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import TeacherBatch
from .losses import gather_candidate_logits as _gather


def multi_negative_winner_loss(
    proxy_logits: torch.Tensor,
    winner_ids: torch.Tensor,
    negative_ids: torch.Tensor,
    negative_mask: torch.Tensor,
    tau_w: float = 0.3,
) -> torch.Tensor:
    """Soft multi-negative winner-set loss.

    L = tau * log(1 + sum_h exp((z_h - z_t) / tau)), averaged over rows with >=1 negative.
    """
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner = proxy_logits[row, winner_ids.clamp(min=0, max=proxy_logits.shape[-1] - 1)]
    safe_neg = negative_ids.clamp(min=0, max=proxy_logits.shape[-1] - 1)
    neg_logits = torch.gather(proxy_logits, 1, safe_neg)
    logits = (neg_logits - winner.unsqueeze(1)) / max(tau_w, 1e-6)
    logits = logits.masked_fill(~negative_mask, -1e4)
    # tau * log(1 + sum_h exp((z_h - z_t)/tau)) = tau * logaddexp(0, logsumexp(...))
    lse = torch.logsumexp(logits, dim=1)
    loss = tau_w * torch.logaddexp(torch.zeros_like(lse), lse)
    has_neg = negative_mask.any(dim=1)
    if not has_neg.any():
        return proxy_logits.sum() * 0.0
    return loss[has_neg].mean()


def censored_intruder_loss(
    proxy_logits: torch.Tensor,
    boundary_ids: torch.Tensor,
    intruder_ids: torch.Tensor,
    intruder_mask: torch.Tensor,
    *,
    tau_c: float = 0.4,
    xi: float = 0.0,
) -> torch.Tensor:
    """Encourage proxy intruders to sit at/below the victim Top-k boundary token."""
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    boundary = proxy_logits[row, boundary_ids.clamp(min=0, max=proxy_logits.shape[-1] - 1)]
    safe = intruder_ids.clamp(min=0, max=proxy_logits.shape[-1] - 1)
    z_j = torch.gather(proxy_logits, 1, safe)
    logits = (z_j - boundary.unsqueeze(1) - xi) / max(tau_c, 1e-6)
    per = tau_c * F.softplus(logits)
    per = per.masked_fill(~intruder_mask, 0.0)
    denom = intruder_mask.sum(dim=1).clamp_min(1).float()
    row_loss = per.sum(dim=1) / denom
    has = intruder_mask.any(dim=1)
    if not has.any():
        return proxy_logits.sum() * 0.0
    return row_loss[has].mean()


def finite_margin_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    *,
    temperature_p: float = 1.0,
    tau_m: float = 0.3,
    delta_m: float = 0.2,
) -> torch.Tensor:
    """Match finite victim winner–candidate margins (Huber), near-boundary weighted."""
    candidate = _gather(proxy_logits, teacher)
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner_match = teacher.token_ids.eq(teacher.winner_ids.unsqueeze(1)) & teacher.mask
    # If winner not in returned set, fall back to argmax score among returned.
    has_winner = winner_match.any(dim=1)
    winner_pos = winner_match.float().argmax(dim=1)
    fallback = teacher.scores.masked_fill(~teacher.mask, -1e9).argmax(dim=1)
    winner_pos = torch.where(has_winner, winner_pos, fallback)
    z_t = candidate[row, winner_pos]
    ell_t = teacher.scores[row, winner_pos]

    delta_v = (ell_t.unsqueeze(1) - teacher.scores).masked_fill(~teacher.mask, 0.0)
    delta_p = ((z_t.unsqueeze(1) - candidate) / max(temperature_p, 1e-6)).masked_fill(~teacher.mask, 0.0)
    non_winner = teacher.mask & ~torch.nn.functional.one_hot(winner_pos, num_classes=teacher.mask.shape[1]).bool()
    # near-boundary weights
    weights = torch.exp(-delta_v / max(tau_m, 1e-6)).masked_fill(~non_winner, 0.0)
    weight_sum = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    bar_w = weights / weight_sum
    residual = delta_p - delta_v
    huber = F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=delta_m)
    row_loss = (bar_w * huber).sum(dim=1)
    valid = non_winner.any(dim=1)
    if not valid.any():
        return proxy_logits.sum() * 0.0
    return row_loss[valid].mean()


def symmetric_kl(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Per-row symmetric KL between softmax(logits/T) and softmax(ref/T)."""
    t = max(temperature, 1e-6)
    log_p = F.log_softmax(logits / t, dim=-1)
    log_q = F.log_softmax(ref_logits / t, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    return 0.5 * ((q * (log_q - log_p)).sum(-1) + (p * (log_p - log_q)).sum(-1))


def estimate_margin_temperature(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    eps: float = 1e-3,
) -> float:
    """Fit a positive scalar T_p from proxy/victim margin ratios on exposed candidates."""
    candidate = _gather(proxy_logits, teacher)
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner_match = teacher.token_ids.eq(teacher.winner_ids.unsqueeze(1)) & teacher.mask
    has_winner = winner_match.any(dim=1)
    winner_pos = winner_match.float().argmax(dim=1)
    fallback = teacher.scores.masked_fill(~teacher.mask, -1e9).argmax(dim=1)
    winner_pos = torch.where(has_winner, winner_pos, fallback)
    z_t = candidate[row, winner_pos]
    ell_t = teacher.scores[row, winner_pos]
    delta_v = (ell_t.unsqueeze(1) - teacher.scores).clamp_min(0.0)
    delta_p = (z_t.unsqueeze(1) - candidate).clamp_min(0.0)
    non_winner = teacher.mask & ~F.one_hot(winner_pos, num_classes=teacher.mask.shape[1]).bool()
    usable = non_winner & (delta_p > eps) & (delta_v > eps)
    if not usable.any():
        return 1.0
    ratios = (delta_p[usable] / delta_v[usable]).detach().float()
    return float(ratios.median().clamp(0.25, 4.0).item())
