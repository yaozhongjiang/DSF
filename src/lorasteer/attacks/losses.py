from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .common import TeacherBatch, stable_softmax


@dataclass
class LossOutput:
    total: torch.Tensor
    components: dict[str, torch.Tensor]


def gather_candidate_logits(proxy_logits: torch.Tensor, teacher: TeacherBatch) -> torch.Tensor:
    safe_ids = teacher.token_ids.clamp(min=0, max=proxy_logits.shape[-1] - 1)
    return torch.gather(proxy_logits, dim=1, index=safe_ids)


def candidate_kd_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    temperature: float = 1.0,
) -> torch.Tensor:
    teacher_probs = stable_softmax(teacher.scores, teacher.mask, temperature)
    candidate_logits = gather_candidate_logits(proxy_logits, teacher) / temperature
    candidate_logits = candidate_logits.masked_fill(~teacher.mask, -torch.inf)
    proxy_log_probs = torch.log_softmax(candidate_logits, dim=-1)
    loss = -(teacher_probs * proxy_log_probs).sum(dim=-1)
    return loss.mean() * (temperature**2)


def fvccd_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    temperature: float = 1.0,
) -> torch.Tensor:
    logits = proxy_logits.float()
    teacher_probs = stable_softmax(teacher.scores.float(), teacher.mask, temperature)
    # Explicit logsumexp form stays in fp32 and matches log_softmax.
    scaled = logits / temperature
    log_probs = scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)
    candidate_log_probs = torch.gather(
        log_probs,
        dim=1,
        index=teacher.token_ids.clamp(min=0, max=logits.shape[-1] - 1),
    )
    candidate_log_probs = candidate_log_probs.masked_fill(~teacher.mask, 0.0)
    loss = -(teacher_probs * candidate_log_probs).sum(dim=-1)
    return loss.mean() * (temperature**2)


def score_mse_loss(proxy_logits: torch.Tensor, teacher: TeacherBatch, centered: bool = False) -> torch.Tensor:
    candidate_logits = gather_candidate_logits(proxy_logits, teacher)
    target = teacher.scores
    if centered:
        denom = teacher.mask.sum(dim=-1, keepdim=True).clamp_min(1)
        candidate_logits = candidate_logits - (candidate_logits * teacher.mask).sum(-1, keepdim=True) / denom
        target = target - (target * teacher.mask).sum(-1, keepdim=True) / denom
    diff = (candidate_logits - target).pow(2).masked_fill(~teacher.mask, 0.0)
    return (diff.sum(-1) / teacher.mask.sum(-1).clamp_min(1)).mean()


def pairwise_rank_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    margin: float = 0.0,
    adjacent_only: bool = False,
    margin_mode: str = "fixed",
    gamma: float = 0.8,
    head_k: int = 0,
    freeze_head: bool = False,
    cross_band: bool = False,
) -> torch.Tensor:
    """Pairwise ranking hinge (softplus).

    margin_mode:
      - fixed: require S_win - S_lose > margin
      - teacher: require S_win - S_lose > gamma * (T_win - T_lose)

    Rank-band isolation (mechanism, not a hyper-tweak):
      - head_k>0: only form pairs among teacher ranks [head_k..) by default
      - freeze_head: detach student scores for teacher Top-head_k (no pairwise grad into head)
      - cross_band: also add head≻tail constraints with head detached (pushes false invaders down)
    """
    candidate_logits = gather_candidate_logits(proxy_logits, teacher)
    losses: list[torch.Tensor] = []
    use_teacher = str(margin_mode).lower() == "teacher"
    hk = max(0, int(head_k))
    for row in range(proxy_logits.shape[0]):
        valid = teacher.mask[row]
        target_scores = teacher.scores[row, valid]
        student_scores = candidate_logits[row, valid]
        if target_scores.numel() < 2:
            continue
        order = torch.argsort(target_scores, descending=True)
        ordered_s = student_scores[order]
        ordered_t = target_scores[order]
        n = int(ordered_s.numel())
        if hk > 0 and hk < n:
            head_s = ordered_s[:hk]
            tail_s = ordered_s[hk:]
            head_t = ordered_t[:hk]
            tail_t = ordered_t[hk:]
            if freeze_head:
                head_s = head_s.detach()
            # Tail-tail pairs: reshuffle long-tail without touching head scaffold.
            if tail_s.numel() >= 2:
                if adjacent_only:
                    s_diff = tail_s[:-1] - tail_s[1:]
                    if use_teacher:
                        t_diff = (tail_t[:-1] - tail_t[1:]).clamp_min(0.0)
                        m = float(gamma) * t_diff
                    else:
                        m = margin
                    losses.append(F.softplus(-(s_diff - m)).mean())
                else:
                    upper, lower = torch.triu_indices(
                        tail_s.numel(), tail_s.numel(), offset=1, device=tail_s.device
                    )
                    s_diff = tail_s[upper] - tail_s[lower]
                    if use_teacher:
                        t_diff = (tail_t[upper] - tail_t[lower]).clamp_min(0.0)
                        m = float(gamma) * t_diff
                    else:
                        m = margin
                    losses.append(F.softplus(-(s_diff - m)).mean())
            # Optional head≻tail with frozen head: clear tail invaders under the head.
            if cross_band and head_s.numel() > 0 and tail_s.numel() > 0:
                # Broadcast: each head vs each tail where teacher agrees head≻tail.
                s_diff = head_s.unsqueeze(1) - tail_s.unsqueeze(0)
                t_diff = (head_t.unsqueeze(1) - tail_t.unsqueeze(0)).clamp_min(0.0)
                if use_teacher:
                    m = float(gamma) * t_diff
                else:
                    m = margin
                losses.append(F.softplus(-(s_diff - m)).mean())
            continue
        # Full-band (legacy Active) path.
        if adjacent_only:
            s_diff = ordered_s[:-1] - ordered_s[1:]
            if use_teacher:
                t_diff = (ordered_t[:-1] - ordered_t[1:]).clamp_min(0.0)
                m = float(gamma) * t_diff
            else:
                m = margin
            losses.append(F.softplus(-(s_diff - m)).mean())
        else:
            upper, lower = torch.triu_indices(ordered_s.numel(), ordered_s.numel(), offset=1, device=ordered_s.device)
            s_diff = ordered_s[upper] - ordered_s[lower]
            if use_teacher:
                t_diff = (ordered_t[upper] - ordered_t[lower]).clamp_min(0.0)
                m = float(gamma) * t_diff
            else:
                m = margin
            losses.append(F.softplus(-(s_diff - m)).mean())
    if not losses:
        return proxy_logits.sum() * 0.0
    return torch.stack(losses).mean()


def winner_nll_loss(proxy_logits: torch.Tensor, teacher: TeacherBatch) -> torch.Tensor:
    """Full-vocab NLL on the teacher Top-1 token — hard Head lock."""
    logp = torch.log_softmax(proxy_logits.float(), dim=-1)
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    return -logp[row, teacher.winner_ids].mean()


def topk_kl_anchor_loss(
    student_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """KL(anchor_top-k || student_top-k): lock head mass to a frozen scaffold."""
    k = max(1, min(int(k), student_logits.shape[-1]))
    top_idx = torch.topk(anchor_logits, k=k, dim=-1).indices
    a = torch.gather(anchor_logits, dim=-1, index=top_idx)
    s = torch.gather(student_logits, dim=-1, index=top_idx)
    log_pa = torch.log_softmax(a.float(), dim=-1)
    log_ps = torch.log_softmax(s.float(), dim=-1)
    pa = log_pa.exp()
    return (pa * (log_pa - log_ps)).sum(dim=-1).mean()


def teacher_topk_kl_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    k: int = 3,
) -> torch.Tensor:
    """KL(teacher_top-k || student_top-k) on oracle candidate scores.

    Single-stage head lock: pairwise may reshuffle the tail, but the teacher's
    Top-k mass on exposed candidates must stay matched.
    """
    candidate_logits = gather_candidate_logits(proxy_logits, teacher)
    losses: list[torch.Tensor] = []
    for row in range(proxy_logits.shape[0]):
        valid = teacher.mask[row]
        t_scores = teacher.scores[row, valid].float()
        s_scores = candidate_logits[row, valid].float()
        if t_scores.numel() == 0:
            continue
        kk = max(1, min(int(k), int(t_scores.numel())))
        idx = torch.topk(t_scores, k=kk).indices
        log_pt = torch.log_softmax(t_scores[idx], dim=-1)
        log_ps = torch.log_softmax(s_scores[idx], dim=-1)
        pt = log_pt.exp()
        losses.append((pt * (log_pt - log_ps)).sum())
    if not losses:
        return proxy_logits.sum() * 0.0
    return torch.stack(losses).mean()


def listwise_rank_loss(proxy_logits: torch.Tensor, teacher: TeacherBatch, temperature: float = 1.0) -> torch.Tensor:
    return candidate_kd_loss(proxy_logits, teacher, temperature=temperature)


def winner_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    margins: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    candidate_logits = gather_candidate_logits(proxy_logits, teacher)
    winner_matches = teacher.token_ids.eq(teacher.winner_ids.unsqueeze(1)) & teacher.mask
    winner_position = winner_matches.float().argmax(dim=1)
    row = torch.arange(proxy_logits.shape[0], device=proxy_logits.device)
    winner_scores = candidate_logits[row, winner_position]
    competitor = candidate_logits.masked_fill(winner_matches | ~teacher.mask, -torch.inf).max(dim=1).values
    finite = torch.isfinite(competitor)
    if not finite.any():
        return proxy_logits.sum() * 0.0
    logits = (competitor[finite] - winner_scores[finite] + margins[finite]) / tau
    return F.softplus(logits).mean()


def combined_kd_loss(
    proxy_logits: torch.Tensor,
    teacher: TeacherBatch,
    objective: str,
    temperature: float,
    rank_weight: float = 1.0,
    score_weight: float = 1.0,
    pair_margin_mode: str = "fixed",
    pair_gamma: float = 0.8,
    pair_margin: float = 0.0,
    pair_adjacent_only: bool = False,
    anchor_logits: torch.Tensor | None = None,
    anchor_kl_weight: float = 0.0,
    anchor_topk: int = 3,
    teacher_kl_weight: float = 0.0,
    teacher_kl_topk: int = 3,
    pair_head_k: int = 0,
    pair_freeze_head: bool = False,
    pair_cross_band: bool = False,
    winner_nll_weight: float = 0.0,
) -> LossOutput:
    components: dict[str, torch.Tensor] = {}
    if objective == "candidate_kd":
        components["candidate_kd"] = candidate_kd_loss(proxy_logits, teacher, temperature)
    elif objective == "fvccd":
        components["fvccd"] = fvccd_loss(proxy_logits, teacher, temperature)
    elif objective == "score_mse":
        components["score_mse"] = score_mse_loss(proxy_logits, teacher)
    elif objective == "pairwise":
        if float(score_weight) != 0.0:
            components["fvccd"] = fvccd_loss(proxy_logits, teacher, temperature) * score_weight
        if float(rank_weight) != 0.0:
            components["pairwise"] = pairwise_rank_loss(
                proxy_logits,
                teacher,
                margin=pair_margin,
                adjacent_only=pair_adjacent_only,
                margin_mode=pair_margin_mode,
                gamma=pair_gamma,
                head_k=pair_head_k,
                freeze_head=pair_freeze_head,
                cross_band=pair_cross_band,
            ) * rank_weight
    elif objective == "listwise":
        components["fvccd"] = fvccd_loss(proxy_logits, teacher, temperature) * score_weight
        components["listwise"] = listwise_rank_loss(proxy_logits, teacher, temperature) * rank_weight
    else:
        raise ValueError(f"Unknown objective: {objective}")
    if anchor_logits is not None and float(anchor_kl_weight) > 0.0:
        components["anchor_kl"] = topk_kl_anchor_loss(
            proxy_logits, anchor_logits, k=anchor_topk
        ) * float(anchor_kl_weight)
    if float(teacher_kl_weight) > 0.0:
        components["teacher_kl"] = teacher_topk_kl_loss(
            proxy_logits, teacher, k=teacher_kl_topk
        ) * float(teacher_kl_weight)
    if float(winner_nll_weight) > 0.0:
        components["winner_nll"] = winner_nll_loss(proxy_logits, teacher) * float(winner_nll_weight)
    if not components:
        zero = proxy_logits.sum() * 0.0
        return LossOutput(total=zero, components={"total": zero})
    total = torch.stack(list(components.values())).sum()
    return LossOutput(total=total, components=components)
