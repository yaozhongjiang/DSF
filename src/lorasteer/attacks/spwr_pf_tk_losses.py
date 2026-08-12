"""SPWR-PF-TK v2 primitives: membership/swap/winner features, projection, score β."""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .spwr_pf_losses import fit_l1_logistic, fit_l1_multinomial, predict_logistic, predict_multinomial, wilson_lcb


def topk_ids(logits: torch.Tensor, k: int) -> torch.Tensor:
    return torch.topk(logits, k=min(k, logits.shape[-1]), dim=-1).indices


def candidate_union(
    logits_by_expert: Sequence[torch.Tensor],
    *,
    ref_index: int,
    k: int,
    m: int,
) -> list[list[int]]:
    """Per-row union U = TopK(R) ∪ ∪_e TopM(e)."""
    bsz = logits_by_expert[0].shape[0]
    out: list[list[int]] = []
    for row in range(bsz):
        u: set[int] = set(topk_ids(logits_by_expert[ref_index][row : row + 1], k)[0].tolist())
        for z in logits_by_expert:
            u |= set(topk_ids(z[row : row + 1], m)[0].tolist())
        out.append(sorted(u))
    return out


def token_membership_features(
    logits_by_expert: Sequence[torch.Tensor],
    *,
    ref_index: int,
    token_ids: Sequence[int],
    k: int = 10,
) -> torch.Tensor:
    """ψ(x,c) for a batch of tokens belonging to the *same* prompt row.

    logits_by_expert: list of [V] (single prompt) or we pass [1,V] and token_ids list.
    Returns [N_tok, D].
    """
    scaled = [z.float().reshape(-1) for z in logits_by_expert]
    logp = [F.log_softmax(z, dim=-1) for z in scaled]
    e = len(scaled)
    feats = []
    c_rk = int(torch.topk(scaled[ref_index], k=min(k, scaled[ref_index].numel())).indices[-1].item())
    log_rk = float(logp[ref_index][c_rk].item())
    for c in token_ids:
        ranks, lps = [], []
        votes = 0
        for i in range(e):
            # rank via count of better scores
            r = int((scaled[i] > scaled[i][c]).sum().item()) + 1
            ranks.append(float(r))
            lps.append(float(logp[i][c].item()))
            if r <= k:
                votes += 1
        ranks_t = torch.tensor(ranks)
        lps_t = torch.tensor(lps)
        tv = float((lps_t[1:] - lps_t[:-1]).abs().sum().item()) if e > 1 else 0.0
        feats.append(
            [
                ranks[ref_index],
                float(ranks_t.min()),
                float(ranks_t.mean()),
                lps[ref_index],
                float(lps_t.max()),
                float(lps_t.mean()),
                float(lps_t.var(unbiased=False)),
                votes / float(e),
                lps[ref_index] - log_rk,
                tv,
            ]
        )
    return torch.tensor(feats, dtype=torch.float32)


def winner_features(
    logits_by_expert: Sequence[torch.Tensor],
    *,
    ref_index: int,
    token_ids: Sequence[int],
    membership_probs: Sequence[float] | None = None,
    k: int = 10,
) -> torch.Tensor:
    """ψ₁(x,c) including expert winner votes and Top-1/2 margin."""
    base = token_membership_features(logits_by_expert, ref_index=ref_index, token_ids=token_ids, k=k)
    scaled = [z.float().reshape(-1) for z in logits_by_expert]
    winners = [int(z.argmax().item()) for z in scaled]
    extra = []
    for i, c in enumerate(token_ids):
        vote1 = sum(1 for w in winners if w == c) / float(len(winners))
        z_r = scaled[ref_index]
        top2 = torch.topk(z_r, k=2).values
        m12 = float((top2[0] - top2[1]).item())
        is_r_win = 1.0 if winners[ref_index] == c else 0.0
        pi = float(membership_probs[i]) if membership_probs is not None else 0.0
        extra.append([vote1, m12, is_r_win, pi, float(z_r[c].item())])
    return torch.cat([base, torch.tensor(extra, dtype=torch.float32)], dim=-1)


def swap_pair_features(
    psi_j: torch.Tensor,
    psi_c: torch.Tensor,
    pi_j: float,
    pi_c: float,
) -> torch.Tensor:
    """χ(x,j,c) = [ψ(j), ψ(c), ψ(j)-ψ(c), π_j, π_c]."""
    return torch.cat([psi_j, psi_c, psi_j - psi_c, torch.tensor([pi_j, pi_c], dtype=psi_j.dtype)])


def risk_sensitive_swap_score(
    p_plus: float,
    p_minus: float,
    log_p0_j: float,
    log_p0_c: float,
    *,
    lambda_h: float = 2.0,
    lambda_b: float = 0.0,
) -> float:
    return p_plus - lambda_h * p_minus + lambda_b * (log_p0_j - log_p0_c)


def select_best_swap(
    candidates: list[tuple[int, int, float, float, float, float]],
    *,
    tau_plus: float,
    tau_minus: float,
    delta_swap: float,
    lambda_h: float,
    lambda_b: float,
) -> tuple[int, int] | None:
    """candidates: (j, c, P(+1), P(-1), log_p0_j, log_p0_c). J_max=1."""
    best = None
    best_g = -1e9
    for j, c, pp, pm, lj, lc in candidates:
        if pp < tau_plus or pm > tau_minus:
            continue
        g = risk_sensitive_swap_score(pp, pm, lj, lc, lambda_h=lambda_h, lambda_b=lambda_b)
        if g >= delta_swap and g > best_g:
            best_g = g
            best = (j, c)
    return best


def feasibility_ok(
    r: torch.Tensor,
    *,
    t_star_local: int,
    s_star_local: Sequence[int],
    eps1: float,
    epsk: float,
) -> bool:
    s = list(s_star_local)
    if t_star_local not in s:
        return False
    others = [i for i in s if i != t_star_local]
    if others and float(r[t_star_local] - max(float(r[i]) for i in others)) < eps1 - 1e-12:
        return False
    out = [i for i in range(r.numel()) if i not in s]
    if out and float(min(float(r[i]) for i in s) - max(float(r[j]) for j in out)) < epsk - 1e-12:
        return False
    return True


def fast_patch(
    r0: torch.Tensor,
    *,
    t_star_local: int,
    s_star_local: Sequence[int],
    eps1: float,
    epsk: float,
) -> torch.Tensor:
    r = r0.clone()
    s = list(s_star_local)
    out = [i for i in range(r.numel()) if i not in s]
    b3 = (max(float(r0[j]) for j in out) if out else float(r0.min()) - 1.0) + epsk
    for c in s:
        if c == t_star_local:
            continue
        r[c] = max(float(r0[c]), b3)
    others = [i for i in s if i != t_star_local]
    b2 = (max(float(r[i]) for i in others) if others else float(r0[t_star_local])) + eps1
    r[t_star_local] = max(float(r0[t_star_local]), b2)
    return r


def _project_pair(r: torch.Tensor, i: int, j: int, eps: float, w: torch.Tensor) -> None:
    """Weighted bidirectional projection onto r_i - r_j >= eps."""
    vij = max(0.0, eps - float(r[i] - r[j]))
    if vij <= 0:
        return
    wi, wj = float(w[i]), float(w[j])
    denom = wi + wj + 1e-12
    r[i] = float(r[i]) + (wj / denom) * vij
    r[j] = float(r[j]) - (wi / denom) * vij


def fisher_dykstra(
    r0: torch.Tensor,
    p0: torch.Tensor,
    *,
    t_star_local: int,
    s_star_local: Sequence[int],
    eps1: float,
    epsk: float,
    lambda_z: float = 1e-3,
    max_sweeps: int = 16,
    eps_feas: float = 1e-5,
    eps_obj: float = 1e-4,
) -> tuple[torch.Tensor, dict]:
    """Fisher-weighted Dykstra on local support logits."""
    r = r0.clone()
    w = p0.float() * (1.0 - p0.float()) + 2.0 * lambda_z + 1e-8
    s = list(s_star_local)
    out = [i for i in range(r.numel()) if i not in s]
    edges: list[tuple[int, int, float]] = []
    for c in s:
        if c != t_star_local:
            edges.append((t_star_local, c, eps1))
    for c in s:
        for j in out:
            edges.append((c, j, epsk))
    q = {(i, j, eps): torch.zeros_like(r) for (i, j, eps) in edges}
    prev_q = None
    info = {"sweeps": 0, "max_viol": 0.0}
    for sweep in range(max_sweeps):
        info["sweeps"] = sweep + 1
        for e in edges:
            i, j, eps = e
            y = r + q[e]
            y2 = y.clone()
            _project_pair(y2, i, j, eps, w)
            q[e] = y - y2
            r = y2
        max_viol = 0.0
        for i, j, eps in edges:
            max_viol = max(max_viol, max(0.0, eps - float(r[i] - r[j])))
        info["max_viol"] = max_viol
        qs = 0.5 * float((w * (r - r0).pow(2)).sum())
        if prev_q is not None and abs(qs - prev_q) / (abs(prev_q) + 1e-12) <= eps_obj and max_viol <= eps_feas:
            break
        prev_q = qs
        if max_viol <= eps_feas:
            break
    return r, info


def project_distribution(
    p0_full: torch.Tensor,
    *,
    t_star: int,
    s_star: Sequence[int],
    support_ids: Sequence[int],
    eps1: float = 1e-4,
    epsk: float = 1e-4,
    tau_fast: float = 0.02,
    eps_proj: float = 0.05,
    max_sweeps: int = 16,
) -> tuple[torch.Tensor, str]:
    """Return (p_final_full, path) with safe fallback."""
    device = p0_full.device
    dtype = p0_full.dtype
    ids = list(dict.fromkeys(list(s_star) + list(support_ids) + [t_star]))
    # ensure support covers S*
    for c in s_star:
        if c not in ids:
            ids.append(c)
    idx = torch.tensor(ids, device=device, dtype=torch.long)
    p_loc = p0_full.index_select(0, idx).clamp_min(1e-12)
    p_loc = p_loc / p_loc.sum()
    r0 = p_loc.log()
    local = {int(t): i for i, t in enumerate(ids)}
    t_l = local[int(t_star)]
    s_l = [local[int(c)] for c in s_star]

    if feasibility_ok(r0, t_star_local=t_l, s_star_local=s_l, eps1=eps1, epsk=epsk):
        return p0_full, "none"

    r_patch = fast_patch(r0, t_star_local=t_l, s_star_local=s_l, eps1=eps1, epsk=epsk)
    p_patch = F.softmax(r_patch, dim=-1)
    d_patch = float((p_loc * (p_loc.log() - p_patch.clamp_min(1e-12).log())).sum())
    if d_patch <= tau_fast and feasibility_ok(r_patch, t_star_local=t_l, s_star_local=s_l, eps1=eps1, epsk=epsk):
        return _scatter_local_probs(p0_full, ids, p_patch), "fast_patch"

    r_d, info = fisher_dykstra(
        r0, p_loc, t_star_local=t_l, s_star_local=s_l, eps1=eps1, epsk=epsk, max_sweeps=max_sweeps
    )
    p_d = F.softmax(r_d, dim=-1)
    d_kl = float((p_loc * (p_loc.log() - p_d.clamp_min(1e-12).log())).sum())
    ok = (
        info["max_viol"] <= 1e-5
        and d_kl <= eps_proj
        and feasibility_ok(r_d, t_star_local=t_l, s_star_local=s_l, eps1=eps1, epsk=epsk)
        and int(p_d.argmax().item()) == t_l
    )
    if ok:
        return _scatter_local_probs(p0_full, ids, p_d), "dykstra"
    return p0_full, "fallback"


def _scatter_local_probs(p_full: torch.Tensor, ids: Sequence[int], p_loc: torch.Tensor) -> torch.Tensor:
    """Replace mass on support ids with renormalized local probs; keep outside mass proportionally."""
    out = p_full.clone()
    idx = torch.tensor(list(ids), device=p_full.device, dtype=torch.long)
    mass = float(out.index_select(0, idx).sum().clamp_min(1e-12))
    out.index_fill_(0, idx, 0.0)
    out.index_copy_(0, idx, p_loc.to(out.dtype) * mass)
    return out / out.sum().clamp_min(1e-12)


def fit_positive_temperature(
    logits_list: Sequence[torch.Tensor],
    teacher_scores: Sequence[torch.Tensor],
    teacher_ids: Sequence[torch.Tensor],
    teacher_mask: Sequence[torch.Tensor],
    *,
    lo: float = 0.25,
    hi: float = 4.0,
    steps: int = 24,
) -> float:
    """Rank-preserving β>0 minimizing mean raw MSE on exposed scores (mode G approx)."""
    best_b, best = 1.0, float("inf")
    for beta in torch.linspace(lo, hi, steps).tolist():
        loss = 0.0
        n = 0
        for z, sc, ids, mask in zip(logits_list, teacher_scores, teacher_ids, teacher_mask):
            r = F.log_softmax(z.float() * float(beta), dim=-1)
            pred = r[ids.clamp(0, r.numel() - 1)]
            err = (pred - sc.float())[mask].pow(2).mean() if mask.any() else pred.new_zeros(())
            loss += float(err)
            n += 1
        val = loss / max(n, 1)
        if val < best:
            best, best_b = val, float(beta)
    return best_b
