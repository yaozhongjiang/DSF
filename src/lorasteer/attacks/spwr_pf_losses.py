"""SPWR-PF primitives: calibration KL, safe ρ bounds, gate features, Wilson LCB."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .common import TeacherBatch
from .spwr_rc_losses import coarse_kl_loss


def cal_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    *,
    mode: str = "G",
    beta: float = 1.0,
) -> torch.Tensor:
    """Per-batch mean calibration loss under temperature β."""
    return coarse_kl_loss(proxy_logits.float() * float(beta), teacher, mode=mode)


def cal_loss_from_probs(
    probs: torch.Tensor,
    teacher: TeacherBatch,
    *,
    mode: str = "G",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Calibration KL when probabilities are already formed (fusion)."""
    p = probs.float()
    cand_p = torch.gather(
        p, 1, teacher.token_ids.clamp(min=0, max=p.shape[-1] - 1)
    ).masked_fill(~teacher.mask, 0.0)
    m_theta = cand_p.sum(dim=-1).clamp(eps, 1.0 - eps)
    if mode == "L":
        q_v = F.softmax(teacher.scores.float().masked_fill(~teacher.mask, -1e9), dim=-1)
        q_v = q_v.masked_fill(~teacher.mask, 0.0)
        q_theta = cand_p / m_theta.unsqueeze(1)
        q_theta = q_theta.masked_fill(~teacher.mask, 0.0)
        kl = (q_v * (q_v.clamp_min(eps).log() - q_theta.clamp_min(eps).log())).sum(dim=-1)
        return kl.mean()
    logits = (p.clamp_min(eps)).log()
    return coarse_kl_loss(logits, teacher, mode="G", eps=eps)


def agreement_from_logits(
    logits: torch.Tensor,
    teacher: TeacherBatch,
    *,
    k: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-row Top-1 indicator and Top-k overlap fraction."""
    pred = logits.argmax(dim=-1)
    a1 = (pred == teacher.winner_ids).float()
    topk = torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1).indices
    ak = []
    for row in range(logits.shape[0]):
        victim = set(int(t) for t in teacher.token_ids[row, teacher.mask[row]].tolist())
        proxy = set(int(t) for t in topk[row].tolist())
        denom = max(min(k, len(victim)), 1)
        ak.append(len(victim & proxy) / float(denom))
    return a1, torch.tensor(ak, device=logits.device, dtype=logits.dtype)


def mix_probs(p_a: torch.Tensor, p_b: torch.Tensor, rho: torch.Tensor | float) -> torch.Tensor:
    if not torch.is_tensor(rho):
        rho = torch.tensor(rho, device=p_a.device, dtype=p_a.dtype)
    while rho.ndim < p_a.ndim:
        rho = rho.unsqueeze(-1)
    return (1.0 - rho) * p_a + rho * p_b


def safe_rho_top1(
    p_r: torch.Tensor,
    q_cal: torch.Tensor,
    *,
    gamma_safe: float = 0.05,
    max_competitors: int = 64,
) -> torch.Tensor:
    """Closed-form Top-1 safe fusion upper bound ρ₁^safe (per row)."""
    bsz, v = p_r.shape
    m = min(max_competitors, v)
    idx_r = torch.topk(p_r, k=m, dim=-1).indices
    idx_q = torch.topk(q_cal, k=m, dim=-1).indices
    winners = p_r.argmax(dim=-1)
    rhos = []
    for row in range(bsz):
        a = int(winners[row].item())
        cand = set(idx_r[row].tolist()) | set(idx_q[row].tolist())
        cand.discard(a)
        best = 1.0
        p_a = float(p_r[row, a].item())
        q_a = float(q_cal[row, a].item())
        for j in cand:
            d_r = p_a - float(p_r[row, j].item())
            d_q = q_a - float(q_cal[row, j].item())
            if d_r <= 0:
                best = 0.0
                break
            if d_q < d_r:
                denom = d_r - d_q
                if denom <= 1e-12:
                    best = 0.0
                    break
                best = min(best, (1.0 - gamma_safe) * d_r / denom)
        rhos.append(max(0.0, min(1.0, best)))
    return torch.tensor(rhos, device=p_r.device, dtype=p_r.dtype)


def safe_rho_topk(
    p_r: torch.Tensor,
    q_cal: torch.Tensor,
    *,
    k: int = 10,
    gamma_safe: float = 0.05,
    max_outside: int = 64,
) -> torch.Tensor:
    """Closed-form Top-k membership safe bound ρ_k^safe (per row)."""
    bsz, v = p_r.shape
    kk = min(k, v)
    top_r = torch.topk(p_r, k=kk, dim=-1)
    masked = p_r.clone()
    masked.scatter_(1, top_r.indices, -1.0)
    out_r = torch.topk(masked, k=min(max_outside, max(v - kk, 1)), dim=-1).indices
    masked_q = q_cal.clone()
    masked_q.scatter_(1, top_r.indices, -1.0)
    out_q = torch.topk(masked_q, k=min(max_outside, max(v - kk, 1)), dim=-1).indices
    rhos = []
    for row in range(bsz):
        inside = top_r.indices[row].tolist()
        outside = set(out_r[row].tolist()) | set(out_q[row].tolist())
        for c in inside:
            outside.discard(c)
        best = 1.0
        for c in inside:
            for j in outside:
                d_r = float(p_r[row, c].item() - p_r[row, j].item())
                d_q = float(q_cal[row, c].item() - q_cal[row, j].item())
                if d_r <= 0:
                    best = 0.0
                    break
                if d_q < d_r:
                    denom = d_r - d_q
                    if denom <= 1e-12:
                        best = 0.0
                        break
                    best = min(best, (1.0 - gamma_safe) * d_r / denom)
            if best <= 0:
                break
        rhos.append(max(0.0, min(1.0, best)))
    return torch.tensor(rhos, device=p_r.device, dtype=p_r.dtype)


def safe_rho(
    p_r: torch.Tensor,
    q_cal: torch.Tensor,
    *,
    k: int = 10,
    gamma_safe: float = 0.05,
) -> torch.Tensor:
    r1 = safe_rho_top1(p_r, q_cal, gamma_safe=gamma_safe)
    rk = safe_rho_topk(p_r, q_cal, k=k, gamma_safe=gamma_safe)
    return torch.minimum(r1, rk)


def entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = probs.float().clamp_min(eps)
    return -(p * p.log()).sum(dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.float().clamp_min(eps)
    q = q.float().clamp_min(eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def gate_features_from_experts(
    logits_by_expert: Sequence[torch.Tensor],
    *,
    ref_index: int,
    k: int = 10,
    betas: Sequence[float] | None = None,
) -> torch.Tensor:
    """Build local Gate features (no victim scores). logits: list of [B,V].

    Features emphasize R confidence, alt–R disagreement, and alt consensus on a
    challenger token — intended to raise precision without relaxing π₀.
    """
    betas = betas or [1.0] * len(logits_by_expert)
    scaled = [z.float() * float(b) for z, b in zip(logits_by_expert, betas)]
    probs = [F.softmax(z, dim=-1) for z in scaled]
    z_r = scaled[ref_index]
    p_r = probs[ref_index]
    top = torch.topk(z_r, k=min(k + 1, z_r.shape[-1]), dim=-1).values
    m1 = top[:, 0] - top[:, 1]
    mk = top[:, k - 1] - top[:, k] if top.shape[-1] > k else top[:, -1] * 0
    h_r = entropy(p_r)
    p_top1 = p_r.max(dim=-1).values
    others_p = [p for i, p in enumerate(probs) if i != ref_index]
    others_z = [z for i, z in enumerate(scaled) if i != ref_index]
    q = torch.stack(others_p, dim=0).mean(dim=0) if others_p else p_r
    d_js = js_divergence(p_r, q)
    top_r = torch.topk(p_r, k=min(k, p_r.shape[-1]), dim=-1).indices
    top_q = torch.topk(q, k=min(k, q.shape[-1]), dim=-1).indices
    jac = []
    for row in range(p_r.shape[0]):
        a = set(top_r[row].tolist())
        b = set(top_q[row].tolist())
        jac.append(1.0 - len(a & b) / float(k))
    d_jac = torch.tensor(jac, device=p_r.device, dtype=p_r.dtype)

    winners = torch.stack([p.argmax(dim=-1) for p in probs], dim=0)  # [E,B]
    e, bsz = winners.shape
    w_r = winners[ref_index]
    alt_w = torch.stack([winners[i] for i in range(e) if i != ref_index], dim=0) if e > 1 else winners[:0]
    n_alt = max(alt_w.shape[0], 1)
    if alt_w.numel():
        disagree = (alt_w != w_r.unsqueeze(0)).float()
        frac_disagree = disagree.mean(dim=0)
        # Plurality challenger among disagreeing alts (vectorized per row).
        max_agree = []
        chal_ids = []
        for row in range(bsz):
            tokens = alt_w[:, row]
            mask = tokens != w_r[row]
            if not bool(mask.any()):
                max_agree.append(0.0)
                chal_ids.append(int(w_r[row].item()))
                continue
            toks = tokens[mask]
            vals, counts = torch.unique(toks, return_counts=True)
            j = int(counts.argmax().item())
            max_agree.append(float(counts[j].item()) / float(n_alt))
            chal_ids.append(int(vals[j].item()))
        max_chal_agree = torch.tensor(max_agree, device=p_r.device, dtype=p_r.dtype)
        chal = torch.tensor(chal_ids, device=p_r.device, dtype=torch.long)
    else:
        frac_disagree = m1 * 0
        max_chal_agree = m1 * 0
        chal = w_r

    # Mean JS(alt_i, R)
    if others_p:
        js_alts = torch.stack([js_divergence(p_r, p) for p in others_p], dim=0).mean(dim=0)
        h_alts = torch.stack([entropy(p) for p in others_p], dim=0).mean(dim=0)
        h_gap = h_alts - h_r
    else:
        js_alts = d_js
        h_gap = m1 * 0

    # R logit / prob gap vs challenger; alt margin favoring challenger.
    gather_r_win = z_r.gather(1, w_r.unsqueeze(1)).squeeze(1)
    gather_r_chal = z_r.gather(1, chal.unsqueeze(1)).squeeze(1)
    r_gap_chal = gather_r_win - gather_r_chal
    p_r_chal = p_r.gather(1, chal.unsqueeze(1)).squeeze(1)
    if others_z:
        alt_margins = []
        for z in others_z:
            z_chal = z.gather(1, chal.unsqueeze(1)).squeeze(1)
            z_rwin = z.gather(1, w_r.unsqueeze(1)).squeeze(1)
            alt_margins.append(z_chal - z_rwin)
        chal_alt_margin = torch.stack(alt_margins, dim=0).mean(dim=0)
    else:
        chal_alt_margin = m1 * 0

    vote_ent = []
    for row in range(bsz):
        _vals, counts = torch.unique(winners[:, row], return_counts=True)
        freq = counts.float() / float(e)
        vote_ent.append(float((-(freq * freq.clamp_min(1e-8).log())).sum()))
    h_vote = torch.tensor(vote_ent, device=p_r.device, dtype=p_r.dtype)
    margins = []
    for z in scaled:
        tt = torch.topk(z, k=2, dim=-1).values
        margins.append(tt[:, 0] - tt[:, 1])
    margins_t = torch.stack(margins, dim=0)
    tv_m = (margins_t[1:] - margins_t[:-1]).abs().sum(dim=0) if e > 1 else m1 * 0
    f_win = (winners[1:] != winners[:-1]).float().sum(dim=0) if e > 1 else m1 * 0
    margin_std = margins_t.std(dim=0) if e > 1 else m1 * 0
    m = min(32, p_r.shape[-1])
    bank = [torch.topk(p, k=m, dim=-1).values for p in probs]
    bank_t = torch.stack(bank, dim=0)
    mean_b = bank_t.mean(dim=0, keepdim=True)
    v_bank = (bank_t - mean_b).pow(2).mean(dim=(0, 2))
    # Normalized confidence: large margin / entropy → harder to justify repair.
    conf_ratio = m1 / (h_r + 1e-3)
    return torch.stack(
        [
            m1,
            mk,
            h_r,
            d_js,
            d_jac,
            h_vote,
            f_win,
            tv_m,
            v_bank,
            m1.clamp_min(1e-6).reciprocal(),
            p_top1,
            frac_disagree,
            max_chal_agree,
            js_alts,
            h_gap,
            r_gap_chal,
            p_r_chal,
            chal_alt_margin,
            margin_std,
            conf_ratio,
        ],
        dim=-1,
    )


def alt_challenger_consensus(
    logits_by_expert: Sequence[torch.Tensor],
    *,
    ref_index: int,
    betas: Sequence[float] | None = None,
    min_agree: int = 2,
) -> torch.Tensor:
    """Hard filter: ≥min_agree alts share a winner different from R (bool [B])."""
    betas = betas or [1.0] * len(logits_by_expert)
    winners = torch.stack(
        [(z.float() * float(b)).argmax(dim=-1) for z, b in zip(logits_by_expert, betas)],
        dim=0,
    )
    e, bsz = winners.shape
    w_r = winners[ref_index]
    alts = [winners[i] for i in range(e) if i != ref_index]
    if not alts:
        return torch.zeros(bsz, dtype=torch.bool, device=w_r.device)
    alt_w = torch.stack(alts, dim=0)
    out = []
    for row in range(bsz):
        mask = alt_w[:, row] != w_r[row]
        if int(mask.sum().item()) < int(min_agree):
            out.append(False)
            continue
        toks = alt_w[mask, row]
        _vals, counts = torch.unique(toks, return_counts=True)
        out.append(bool(int(counts.max().item()) >= int(min_agree)))
    return torch.tensor(out, device=w_r.device, dtype=torch.bool)


def wilson_lcb(successes: int, n: int, z: float = 1.6448536269514722) -> float:
    """One-sided 95% Wilson lower confidence bound for a proportion."""
    if n <= 0:
        return 0.0
    phat = successes / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = phat + z2 / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z2 / (4 * n)) / n)
    return max(0.0, (center - margin) / denom)


def fit_l1_logistic(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    l1: float = 0.01,
    lr: float = 0.05,
    steps: int = 800,
    class_weight: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (weight, bias) for binary logistic with L1 on weights."""
    x = x.float()
    y = y.float()
    n, d = x.shape
    w = torch.zeros(d)
    b = torch.zeros(())
    pos = float(y.sum().clamp_min(1.0))
    neg = float((1 - y).sum().clamp_min(1.0))
    wp = (pos + neg) / (2 * pos) if class_weight else 1.0
    wn = (pos + neg) / (2 * neg) if class_weight else 1.0
    for _ in range(steps):
        logits = x @ w + b
        p = torch.sigmoid(logits)
        wrow = torch.where(y > 0.5, torch.full_like(y, wp), torch.full_like(y, wn))
        err = (p - y) * wrow
        grad_w = (x.t() @ err) / n + l1 * torch.sign(w)
        grad_b = err.mean()
        w = w - lr * grad_w
        b = b - lr * grad_b
    return w.detach(), b.detach()


def fit_l1_multinomial(
    x: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    *,
    l1: float = 0.01,
    lr: float = 0.05,
    steps: int = 800,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (W[d,C], bias[C]) for multinomial logistic."""
    x = x.float()
    y = y.long()
    n, d = x.shape
    W = torch.zeros(d, n_classes)
    bias = torch.zeros(n_classes)
    for _ in range(steps):
        logits = x @ W + bias
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        onehot = F.one_hot(y.clamp(0, n_classes - 1), n_classes).float()
        err = (p - onehot) / n
        grad_W = x.t() @ err + l1 * torch.sign(W)
        grad_b = err.sum(dim=0)
        W = W - lr * grad_W
        bias = bias - lr * grad_b
    return W.detach(), bias.detach()


def predict_logistic(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.float() @ w.to(x.device) + b.to(x.device))


def predict_multinomial(x: torch.Tensor, W: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.softmax(x.float() @ W.to(x.device) + bias.to(x.device), dim=-1)
