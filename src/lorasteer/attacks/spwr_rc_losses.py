"""SPWR-RC loss primitives: coarse (k+1) KL, residual repairs, rank gaps."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import TeacherBatch
from .losses import gather_candidate_logits


def _victim_probs(teacher: TeacherBatch, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Global-mode victim probs on returned candidates + mass M_v."""
    # scores are logprobs under mode G
    p = torch.exp(teacher.scores.float()).masked_fill(~teacher.mask, 0.0)
    mass_raw = p.sum(dim=-1)
    # Keep mass strictly inside (0,1) in float32 (1e-8 is not representable vs 1.0).
    hi = 1.0 - eps
    overflow = mass_raw > hi
    scale = torch.where(overflow, hi / mass_raw.clamp_min(eps), torch.ones_like(mass_raw))
    p = p * scale.unsqueeze(1)
    mass = p.sum(dim=-1).clamp(eps, hi)
    return p, mass


def coarse_kl_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    *,
    mode: str = "G",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Coarse (k+1)-class KL (mode G) or conditional KL (mode L)."""
    logits = proxy_logits.float()
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    cand_p = torch.gather(
        p, 1, teacher.token_ids.clamp(min=0, max=logits.shape[-1] - 1)
    ).masked_fill(~teacher.mask, 0.0)
    m_theta = cand_p.sum(dim=-1).clamp(eps, 1.0 - eps)

    if mode == "L":
        # Local/conditional only over returned set.
        q_v = F.softmax(teacher.scores.float().masked_fill(~teacher.mask, -1e9), dim=-1)
        q_v = q_v.masked_fill(~teacher.mask, 0.0)
        q_theta = cand_p / m_theta.unsqueeze(1)
        q_theta = q_theta.masked_fill(~teacher.mask, 0.0)
        # KL(q_v || q_theta)
        log_q_theta = (q_theta.clamp_min(eps)).log()
        kl = (q_v * (q_v.clamp_min(eps).log() - log_q_theta)).sum(dim=-1)
        return kl.mean()

    # Mode G: coarse KL with tail bucket.
    p_v, m_v = _victim_probs(teacher, eps=eps)
    # Bern(M) KL
    bern = m_v * (m_v.log() - m_theta.log()) + (1 - m_v) * ((1 - m_v).log() - (1 - m_theta).log())
    q_v = (p_v / m_v.unsqueeze(1)).masked_fill(~teacher.mask, 0.0)
    q_theta = (cand_p / m_theta.unsqueeze(1)).masked_fill(~teacher.mask, 0.0)
    cond = (q_v * (q_v.clamp_min(eps).log() - q_theta.clamp_min(eps).log())).sum(dim=-1)
    return (bern + m_v * cond).mean()


def winner_repair_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    error_mask: torch.Tensor,
    *,
    margin_max: float = 0.30,
) -> torch.Tensor:
    """Squared hinge repair on Top-1 errors only."""
    if not error_mask.any():
        return proxy_logits.sum() * 0.0
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner = teacher.winner_ids
    z = proxy_logits.float()
    z_t = z[row, winner.clamp(min=0, max=z.shape[-1] - 1)]
    # strongest competitor ≠ winner
    z_comp = z.clone()
    z_comp[row, winner.clamp(min=0, max=z.shape[-1] - 1)] = -1e9
    z_h = z_comp.max(dim=-1).values
    # victim margin from returned top1-top2 scores
    ordered = teacher.scores.float().masked_fill(~teacher.mask, -1e9)
    top2 = torch.topk(ordered, k=min(2, ordered.shape[-1]), dim=-1).values
    if top2.shape[-1] < 2:
        m_v = torch.zeros(proxy_logits.shape[0], device=proxy_logits.device, dtype=z.dtype)
    else:
        m_v = (top2[:, 0] - top2[:, 1]).clamp(0.0, margin_max)
    gap = z_t - z_h
    loss = F.relu(m_v - gap).pow(2)
    return loss[error_mask].mean()


def membership_repair_loss(
    proxy_logits: torch.Tensor,
    missing_ids: torch.Tensor,
    missing_mask: torch.Tensor,
    *,
    k: int,
    eps_tie: float = 1e-4,
) -> torch.Tensor:
    """Push missing victim tokens into proxy Top-k via membership gap hinges."""
    if not missing_mask.any():
        return proxy_logits.sum() * 0.0
    z = proxy_logits.float()
    B, V = z.shape
    k = max(1, min(k, V - 1))
    losses = []
    for b in range(B):
        ids = missing_ids[b, missing_mask[b]]
        if ids.numel() == 0:
            continue
        row = z[b]
        # k-th largest overall as threshold reference via excluding each c
        row_loss = []
        for c in ids.tolist():
            # kth max among others
            others = row.clone()
            others[c] = -1e9
            kappa = torch.topk(others, k=k).values[-1]
            gap = row[c] - kappa
            row_loss.append(F.relu(eps_tie - gap).pow(2))
        losses.append(torch.stack(row_loss).mean())
    if not losses:
        return proxy_logits.sum() * 0.0
    return torch.stack(losses).mean()


def top1_gap(proxy_logits: torch.Tensor, winner_ids: torch.Tensor) -> torch.Tensor:
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    z = proxy_logits.float()
    z_t = z[row, winner_ids.clamp(min=0, max=z.shape[-1] - 1)]
    z_comp = z.clone()
    z_comp[row, winner_ids.clamp(min=0, max=z.shape[-1] - 1)] = -1e9
    return z_t - z_comp.max(dim=-1).values


def membership_gap(
    proxy_logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    k: int,
) -> torch.Tensor:
    """Per-row gaps for given token ids: z(c) - kthmax_{j≠c}."""
    z = proxy_logits.float()
    B, V = z.shape
    k = max(1, min(k, V - 1))
    gaps = []
    for b in range(B):
        c = int(token_ids[b].item())
        others = z[b].clone()
        others[c] = -1e9
        kappa = torch.topk(others, k=k).values[-1]
        gaps.append(z[b, c] - kappa)
    return torch.stack(gaps)


def finite_margin_score_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    *,
    temperature_p: float = 1.0,
    delta_m: float = 0.2,
) -> torch.Tensor:
    """Mode-S fallback: Huber match of winner–candidate score gaps."""
    candidate = gather_candidate_logits(proxy_logits, teacher)
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner_match = teacher.token_ids.eq(teacher.winner_ids.unsqueeze(1)) & teacher.mask
    has = winner_match.any(dim=1)
    pos = winner_match.float().argmax(dim=1)
    fallback = teacher.scores.masked_fill(~teacher.mask, -1e9).argmax(dim=1)
    pos = torch.where(has, pos, fallback)
    z_t = candidate[row, pos]
    ell_t = teacher.scores[row, pos]
    delta_v = (ell_t.unsqueeze(1) - teacher.scores).masked_fill(~teacher.mask, 0.0)
    delta_p = ((z_t.unsqueeze(1) - candidate) / max(temperature_p, 1e-6)).masked_fill(~teacher.mask, 0.0)
    non_w = teacher.mask & ~F.one_hot(pos, num_classes=teacher.mask.shape[1]).bool()
    w = torch.exp(-delta_v.clamp_min(0) / 0.3).masked_fill(~non_w, 0.0)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
    huber = F.huber_loss(delta_p, delta_v, reduction="none", delta=delta_m)
    return (w * huber).sum(dim=1).mean()
