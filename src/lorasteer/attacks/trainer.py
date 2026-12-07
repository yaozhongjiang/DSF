from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import collate_responses, response_margin
from .losses import combined_kd_loss, fvccd_loss, winner_loss


@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 8
    epochs: int = 3
    temperature: float = 1.0
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    objective: str = "fvccd"
    rank_weight: float = 1.0
    score_weight: float = 1.0
    # Teacher-Calibrated Margin for pairwise.
    pair_margin_mode: str = "fixed"  # fixed | teacher
    pair_gamma: float = 0.8
    pair_margin: float = 0.0
    pair_adjacent_only: bool = False
    # Rank-band isolation: pairwise only on teacher ranks [head_k..); optional cross-band.
    pair_head_k: int = 0
    pair_freeze_head: bool = False
    pair_cross_band: bool = False
    # Explicit Top-1 NLL lock (full vocab).
    winner_nll_weight: float = 0.0
    # KL-Anchored Trust Region vs frozen stage-1 scaffold.
    anchor_kl_weight: float = 0.0
    anchor_topk: int = 3
    # Single-stage Teacher Top-k KL head lock (no residual / no KD scaffold).
    teacher_kl_weight: float = 0.0
    teacher_kl_topk: int = 3
    # tm↔kl isolation schedule: none | phase | linear | convex
    # early≈KL/T1 regime, late≈TM/T10 regime.
    isolate_schedule: str = "none"
    isolate_phase_split: float = 0.5
    isolate_convex_alpha: float = 0.5  # weight on late/TM regime for convex
    isolate_early_teacher_kl_weight: float = 6.0
    isolate_early_rank_weight: float = 1.0
    isolate_early_score_weight: float = 1.0
    isolate_early_pair_margin_mode: str = "fixed"
    isolate_early_pair_gamma: float = 0.8
    isolate_early_pair_adjacent_only: bool = False
    isolate_late_teacher_kl_weight: float = 0.0
    isolate_late_rank_weight: float = 1.0
    isolate_late_score_weight: float = 1.0
    isolate_late_pair_margin_mode: str = "teacher"
    isolate_late_pair_gamma: float = 0.8
    isolate_late_pair_adjacent_only: bool = False
    # Residual Pairwise stage-2 (0 disables).
    residual_epochs: int = 0
    residual_lr: float = 5e-5
    residual_rank_weight: float = 1.0
    residual_score_weight: float = 0.0
    residual_objective: str = "pairwise"
    residual_pair_margin_mode: str = "teacher"
    residual_pair_gamma: float = 0.8
    residual_pair_adjacent_only: bool = True
    residual_anchor_kl_weight: float = 8.0
    residual_anchor_topk: int = 3
    # PCGrad between head-KD and pairwise (none | project_pair | project_head | symmetric).
    pcgrad: str = "none"


@dataclass
class DualFuseConfig:
    """Specialists from shared init: head (T1) + optional mid (T3/T5) + tail (T10)."""

    rho: float = 0.5  # mix: (1-ρ)·head + ρ·tail when mid disabled
    fuse_mode: str = "fixed"  # fixed | safe_top1 | safe_topk | safe
    # Mechanism ablation (P0-1): dsf | same_fvccd | same_pairwise | combined_single
    ablation: str = "dsf"
    safe_gamma: float = 0.05
    # Explicit mix weights (normalized). Negative → derive from rho / w_mid.
    w_head: float = -1.0
    w_mid: float = 0.0
    w_tail: float = -1.0
    # Head specialist (Top-k KL / FVCCD focused).
    head_epochs: int = 3
    head_lr: float = 1e-4
    head_teacher_kl_weight: float = 6.0
    head_teacher_kl_topk: int = 3
    head_rank_weight: float = 0.0
    head_score_weight: float = 1.0
    head_pair_margin_mode: str = "fixed"
    head_pair_gamma: float = 0.8
    head_winner_nll_weight: float = 0.5
    # Mid specialist (T3/T5). mid_epochs<=0 disables.
    mid_epochs: int = 0
    mid_lr: float = 1e-4
    mid_teacher_kl_weight: float = 4.0
    mid_teacher_kl_topk: int = 5
    mid_rank_weight: float = 1.0
    mid_score_weight: float = 1.0
    mid_pair_margin_mode: str = "fixed"
    mid_pair_gamma: float = 0.8
    mid_pair_adjacent_only: bool = True
    mid_winner_nll_weight: float = 0.0
    mid_pair_head_k: int = 0
    # Tail specialist (teacher-margin pairwise focused).
    tail_epochs: int = 3
    tail_lr: float = 1e-4
    tail_teacher_kl_weight: float = 0.0
    tail_rank_weight: float = 1.0
    tail_score_weight: float = 1.0
    tail_pair_margin_mode: str = "teacher"
    tail_pair_gamma: float = 0.8
    tail_pair_adjacent_only: bool = False

    def resolved_weights(self) -> tuple[float, float, float]:
        """Return normalized (w_head, w_mid, w_tail)."""
        ablation = str(getattr(self, "ablation", "dsf")).lower()
        if ablation in {"same_fvccd", "same_pairwise"}:
            return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
        if ablation == "combined_single":
            return 1.0, 0.0, 0.0
        mid_on = int(self.mid_epochs) > 0
        wh, wm, wt = float(self.w_head), float(self.w_mid), float(self.w_tail)
        if not mid_on:
            wm = 0.0
            if wh < 0.0 or wt < 0.0:
                rho = float(self.rho)
                return (1.0 - rho), 0.0, rho
        else:
            if wh < 0.0 or wt < 0.0:
                rem = max(0.0, 1.0 - max(wm, 0.0))
                rho = float(self.rho)
                wh = (1.0 - rho) * rem
                wt = rho * rem
                wm = max(wm, 0.0)
        s = wh + wm + wt
        if s <= 1e-12:
            return 1.0, 0.0, 0.0
        return wh / s, wm / s, wt / s


def dsf_specialist_train_config(df: DualFuseConfig, name: str, base_train: TrainConfig) -> TrainConfig:
    """Build one specialist TrainConfig, honoring DualFuseConfig.ablation."""
    ablation = str(getattr(df, "ablation", "dsf")).lower()
    role = name
    if ablation == "same_fvccd":
        role = "head"
    elif ablation == "same_pairwise":
        role = "mid"
    if role == "head":
        return TrainConfig(
            **{
                **base_train.__dict__,
                "objective": "pairwise",
                "epochs": int(df.head_epochs),
                "lr": float(df.head_lr),
                "teacher_kl_weight": float(df.head_teacher_kl_weight),
                "teacher_kl_topk": int(df.head_teacher_kl_topk),
                "rank_weight": float(df.head_rank_weight),
                "score_weight": float(df.head_score_weight),
                "pair_margin_mode": str(df.head_pair_margin_mode),
                "pair_gamma": float(df.head_pair_gamma),
                "winner_nll_weight": float(df.head_winner_nll_weight),
                "pair_head_k": 0,
                "isolate_schedule": "none",
                "residual_epochs": 0,
                "pcgrad": "none",
            }
        )
    if role == "mid":
        return TrainConfig(
            **{
                **base_train.__dict__,
                "objective": "pairwise",
                "epochs": int(df.mid_epochs) if int(df.mid_epochs) > 0 else int(df.tail_epochs),
                "lr": float(df.mid_lr),
                "teacher_kl_weight": float(df.mid_teacher_kl_weight),
                "teacher_kl_topk": int(df.mid_teacher_kl_topk),
                "rank_weight": float(df.mid_rank_weight),
                "score_weight": float(df.mid_score_weight),
                "pair_margin_mode": str(df.mid_pair_margin_mode),
                "pair_gamma": float(df.mid_pair_gamma),
                "pair_adjacent_only": bool(df.mid_pair_adjacent_only),
                "winner_nll_weight": float(df.mid_winner_nll_weight),
                "pair_head_k": int(df.mid_pair_head_k),
                "pair_freeze_head": False,
                "pair_cross_band": False,
                "isolate_schedule": "none",
                "residual_epochs": 0,
                "pcgrad": "none",
            }
        )
    return TrainConfig(
        **{
            **base_train.__dict__,
            "objective": "pairwise",
            "epochs": int(df.tail_epochs),
            "lr": float(df.tail_lr),
            "teacher_kl_weight": float(df.tail_teacher_kl_weight),
            "rank_weight": float(df.tail_rank_weight),
            "score_weight": float(df.tail_score_weight),
            "pair_margin_mode": str(df.tail_pair_margin_mode),
            "pair_gamma": float(df.tail_pair_gamma),
            "pair_adjacent_only": bool(df.tail_pair_adjacent_only),
            "winner_nll_weight": 0.0,
            "pair_head_k": 0,
            "isolate_schedule": "none",
            "residual_epochs": 0,
            "pcgrad": "none",
        }
    )


def kd_loss_from_train_config(cfg: TrainConfig, logits: torch.Tensor, teacher) -> Any:
    return combined_kd_loss(
        logits,
        teacher,
        objective=cfg.objective,
        temperature=cfg.temperature,
        rank_weight=cfg.rank_weight,
        score_weight=cfg.score_weight,
        pair_margin_mode=cfg.pair_margin_mode,
        pair_gamma=cfg.pair_gamma,
        pair_margin=cfg.pair_margin,
        pair_adjacent_only=cfg.pair_adjacent_only,
        teacher_kl_weight=float(cfg.teacher_kl_weight),
        teacher_kl_topk=int(cfg.teacher_kl_topk),
        pair_head_k=int(cfg.pair_head_k),
        pair_freeze_head=bool(cfg.pair_freeze_head),
        pair_cross_band=bool(cfg.pair_cross_band),
        winner_nll_weight=float(cfg.winner_nll_weight),
    )


class DistillationTrainer:
    def __init__(self, backend: LanguageModelBackend, config: TrainConfig):
        self.backend = backend
        self.config = config
        self.optimizer = torch.optim.AdamW(
            backend.trainable_parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.steps = 0
        self.anchor_state: dict[str, torch.Tensor] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "anchor_state": None
            if self.anchor_state is None
            else {k: v.detach().cpu() for k, v in self.anchor_state.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = int(state.get("steps", 0))
        raw = state.get("anchor_state")
        if raw:
            self.anchor_state = {k: v.clone() for k, v in raw.items()}

    def _snapshot(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.backend.trainable_named_parameters()}

    def _load_state(self, state: dict[str, torch.Tensor]) -> None:
        for n, p in self.backend.trainable_named_parameters():
            p.data.copy_(state[n].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def _anchor_logits(self, encoded) -> torch.Tensor | None:
        if self.anchor_state is None:
            return None
        current = self._snapshot()
        self._load_state(self.anchor_state)
        logits = self.backend.next_token_logits(encoded, no_grad=True).float()
        self._load_state(current)
        return logits

    def _isolate_mix(self, u: float) -> float:
        """Return t∈[0,1]: 0=early/KL regime, 1=late/TM regime."""
        cfg = self.config
        sched = str(getattr(cfg, "isolate_schedule", "none")).lower()
        if sched in {"", "none"}:
            return 0.0
        if sched == "phase":
            split = float(getattr(cfg, "isolate_phase_split", 0.5))
            return 0.0 if u < split else 1.0
        if sched == "linear":
            return float(min(1.0, max(0.0, u)))
        if sched == "convex":
            return float(min(1.0, max(0.0, getattr(cfg, "isolate_convex_alpha", 0.5))))
        return 0.0

    def _scheduled_train_weights(self, u: float) -> dict[str, Any]:
        cfg = self.config
        sched = str(getattr(cfg, "isolate_schedule", "none")).lower()
        if sched in {"", "none"}:
            return {
                "rank_weight": float(cfg.rank_weight),
                "score_weight": float(cfg.score_weight),
                "pair_margin_mode": str(cfg.pair_margin_mode),
                "pair_gamma": float(cfg.pair_gamma),
                "pair_adjacent_only": bool(cfg.pair_adjacent_only),
                "teacher_kl_weight": float(cfg.teacher_kl_weight),
                "teacher_kl_topk": int(cfg.teacher_kl_topk),
                "isolate_t": 0.0,
            }
        t = self._isolate_mix(u)
        early_mode = str(getattr(cfg, "isolate_early_pair_margin_mode", "fixed"))
        late_mode = str(getattr(cfg, "isolate_late_pair_margin_mode", "teacher"))
        # Discrete margin mode: switch at midpoint (phase already 0/1).
        mode = late_mode if t >= 0.5 else early_mode
        early_adj = bool(getattr(cfg, "isolate_early_pair_adjacent_only", False))
        late_adj = bool(getattr(cfg, "isolate_late_pair_adjacent_only", False))
        adj = late_adj if t >= 0.5 else early_adj

        def lerp(a: float, b: float) -> float:
            return (1.0 - t) * float(a) + t * float(b)

        return {
            "rank_weight": lerp(
                getattr(cfg, "isolate_early_rank_weight", cfg.rank_weight),
                getattr(cfg, "isolate_late_rank_weight", cfg.rank_weight),
            ),
            "score_weight": lerp(
                getattr(cfg, "isolate_early_score_weight", cfg.score_weight),
                getattr(cfg, "isolate_late_score_weight", cfg.score_weight),
            ),
            "pair_margin_mode": mode,
            "pair_gamma": lerp(
                getattr(cfg, "isolate_early_pair_gamma", cfg.pair_gamma),
                getattr(cfg, "isolate_late_pair_gamma", cfg.pair_gamma),
            ),
            "pair_adjacent_only": adj,
            "teacher_kl_weight": lerp(
                getattr(cfg, "isolate_early_teacher_kl_weight", 6.0),
                getattr(cfg, "isolate_late_teacher_kl_weight", 0.0),
            ),
            "teacher_kl_topk": int(cfg.teacher_kl_topk),
            "isolate_t": t,
        }

    def _pcgrad_apply(self, output) -> dict[str, float]:
        """Conflict-aware backward: project head-KD ↔ pairwise grads (PCGrad).

        Modes:
          none / off: standard total.backward()
          project_pair: protect head; project pairwise off head when conflicting
          project_head: protect pairwise; project head off pairwise
          symmetric: project both onto each other's normal plane
        """
        mode = str(getattr(self.config, "pcgrad", "none")).lower()
        if mode in {"", "none", "off", "false", "0"}:
            output.total.backward()
            return {"pcgrad_conflict": 0.0, "pcgrad_dot": 0.0}

        pair_keys = {"pairwise"}
        head_terms = [v for k, v in output.components.items() if k not in pair_keys]
        pair_terms = [v for k, v in output.components.items() if k in pair_keys]
        if not head_terms or not pair_terms:
            output.total.backward()
            return {"pcgrad_conflict": 0.0, "pcgrad_dot": 0.0}

        head_loss = torch.stack(head_terms).sum()
        pair_loss = torch.stack(pair_terms).sum()
        params = list(self.backend.trainable_parameters())

        def _clone_grads() -> list[torch.Tensor | None]:
            return [None if p.grad is None else p.grad.detach().clone() for p in params]

        self.optimizer.zero_grad(set_to_none=True)
        head_loss.backward(retain_graph=True)
        g_head = _clone_grads()
        self.optimizer.zero_grad(set_to_none=True)
        pair_loss.backward()
        g_pair = _clone_grads()

        def _dot(a: list[torch.Tensor | None], b: list[torch.Tensor | None]) -> torch.Tensor:
            acc: torch.Tensor | None = None
            for x, y in zip(a, b):
                if x is None or y is None:
                    continue
                term = (x * y).sum()
                acc = term if acc is None else acc + term
            if acc is None:
                return torch.zeros((), device=head_loss.device, dtype=head_loss.dtype)
            return acc

        def _norm_sq(a: list[torch.Tensor | None]) -> torch.Tensor:
            acc: torch.Tensor | None = None
            for x in a:
                if x is None:
                    continue
                term = (x * x).sum()
                acc = term if acc is None else acc + term
            if acc is None:
                return torch.ones((), device=head_loss.device, dtype=head_loss.dtype)
            return acc.clamp_min(1e-12)

        def _project(
            src: list[torch.Tensor | None],
            onto: list[torch.Tensor | None],
            *,
            dot: torch.Tensor,
        ) -> list[torch.Tensor | None]:
            coef = dot / _norm_sq(onto)
            out: list[torch.Tensor | None] = []
            for s, o in zip(src, onto):
                if s is None:
                    out.append(None)
                elif o is None:
                    out.append(s)
                else:
                    out.append(s - coef * o)
            return out

        dot = _dot(g_head, g_pair)
        conflict = 0.0
        if float(dot.detach().cpu()) < 0.0:
            conflict = 1.0
            g_head_orig, g_pair_orig = g_head, g_pair
            if mode in {"project_pair", "pair", "symmetric", "both"}:
                g_pair = _project(g_pair_orig, g_head_orig, dot=dot)
            if mode in {"project_head", "head", "symmetric", "both"}:
                g_head = _project(g_head_orig, g_pair_orig, dot=dot)

        self.optimizer.zero_grad(set_to_none=True)
        for p, gh, gp in zip(params, g_head, g_pair):
            if gh is None and gp is None:
                continue
            if gh is None:
                p.grad = gp
            elif gp is None:
                p.grad = gh
            else:
                p.grad = gh + gp
        return {"pcgrad_conflict": conflict, "pcgrad_dot": float(dot.detach().cpu())}

    def _fit_epochs(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        epochs: int,
        objective: str,
        rank_weight: float,
        score_weight: float,
        pair_margin_mode: str,
        pair_gamma: float,
        pair_adjacent_only: bool,
        anchor_kl_weight: float,
        anchor_topk: int,
        callback: Callable[[int, dict[str, float], int, int], None] | None,
        start_epoch: int,
        start_batch: int,
        shuffle_seed: int,
        epoch_offset: int = 0,
        schedule_active: bool = False,
    ) -> dict[str, float]:
        last_metrics: dict[str, float] = {}
        n_batches = max(1, (len(prompts) + self.config.batch_size - 1) // self.config.batch_size)
        for epoch in range(start_epoch, epochs):
            order = list(range(len(prompts)))
            random.Random(shuffle_seed + (epoch_offset + epoch) * 1009).shuffle(order)
            batch_index = 0
            for start in range(0, len(order), self.config.batch_size):
                if epoch == start_epoch and batch_index < start_batch:
                    batch_index += 1
                    continue
                indices = order[start : start + self.config.batch_size]
                batch_prompts = [prompts[index] for index in indices]
                batch_responses = [responses[index] for index in indices]
                encoded = self.backend.encode(batch_prompts)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                teacher = collate_responses(batch_responses, logits.device)
                anchor = None
                if float(anchor_kl_weight) > 0.0 and self.anchor_state is not None:
                    anchor = self._anchor_logits(encoded)
                    if anchor is not None:
                        anchor = anchor.to(device=logits.device, dtype=logits.dtype)

                if schedule_active:
                    u = (epoch + batch_index / float(n_batches)) / float(max(epochs, 1))
                    w = self._scheduled_train_weights(u)
                    rw, sw = w["rank_weight"], w["score_weight"]
                    pmode, pgamma, padj = w["pair_margin_mode"], w["pair_gamma"], w["pair_adjacent_only"]
                    tkl, tktop = w["teacher_kl_weight"], w["teacher_kl_topk"]
                    isolate_t = w["isolate_t"]
                else:
                    rw, sw = rank_weight, score_weight
                    pmode, pgamma, padj = pair_margin_mode, pair_gamma, pair_adjacent_only
                    tkl = float(getattr(self.config, "teacher_kl_weight", 0.0))
                    tktop = int(getattr(self.config, "teacher_kl_topk", 3))
                    isolate_t = 0.0

                output = combined_kd_loss(
                    logits,
                    teacher,
                    objective=objective,
                    temperature=self.config.temperature,
                    rank_weight=rw,
                    score_weight=sw,
                    pair_margin_mode=pmode,
                    pair_gamma=pgamma,
                    pair_margin=self.config.pair_margin,
                    pair_adjacent_only=padj,
                    anchor_logits=anchor,
                    anchor_kl_weight=anchor_kl_weight,
                    anchor_topk=anchor_topk,
                    teacher_kl_weight=tkl,
                    teacher_kl_topk=tktop,
                    pair_head_k=int(getattr(self.config, "pair_head_k", 0)),
                    pair_freeze_head=bool(getattr(self.config, "pair_freeze_head", False)),
                    pair_cross_band=bool(getattr(self.config, "pair_cross_band", False)),
                    winner_nll_weight=float(getattr(self.config, "winner_nll_weight", 0.0)),
                )
                if not torch.isfinite(output.total):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                pcgrad_stats = self._pcgrad_apply(output)
                params = self.backend.trainable_parameters()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in params):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
                self.optimizer.step()
                self.steps += 1
                last_metrics = {name: float(value.detach().cpu()) for name, value in output.components.items()}
                last_metrics["total"] = float(output.total.detach().cpu())
                last_metrics.update(pcgrad_stats)
                if schedule_active:
                    last_metrics["isolate_t"] = float(isolate_t)
                    last_metrics["sched_teacher_kl"] = float(tkl)
                    last_metrics["sched_rank"] = float(rw)
                if callback:
                    callback(self.steps, last_metrics, epoch_offset + epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0
        return last_metrics

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        rng: random.Random | None = None,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        if len(prompts) != len(responses):
            raise ValueError("Prompts and responses must align")
        del rng
        cfg = self.config
        schedule_active = str(getattr(cfg, "isolate_schedule", "none")).lower() not in {"", "none"}
        last_metrics = self._fit_epochs(
            prompts,
            responses,
            epochs=cfg.epochs,
            objective=cfg.objective,
            rank_weight=cfg.rank_weight,
            score_weight=cfg.score_weight,
            pair_margin_mode=cfg.pair_margin_mode,
            pair_gamma=cfg.pair_gamma,
            pair_adjacent_only=cfg.pair_adjacent_only,
            # Stage-1 does not use residual anchor (unless caller pre-set one).
            anchor_kl_weight=cfg.anchor_kl_weight if self.anchor_state is not None else 0.0,
            anchor_topk=cfg.anchor_topk,
            callback=callback,
            start_epoch=start_epoch,
            start_batch=start_batch,
            shuffle_seed=shuffle_seed,
            epoch_offset=0,
            schedule_active=schedule_active,
        )
        if int(cfg.residual_epochs) <= 0:
            return last_metrics

        # Freeze stage-1 scaffold as KL trust-region anchor, then residual pairwise.
        self.anchor_state = self._snapshot()
        self.optimizer = torch.optim.AdamW(
            self.backend.trainable_parameters(),
            lr=float(cfg.residual_lr),
            weight_decay=cfg.weight_decay,
        )
        return self._fit_epochs(
            prompts,
            responses,
            epochs=int(cfg.residual_epochs),
            objective=str(cfg.residual_objective),
            rank_weight=float(cfg.residual_rank_weight),
            score_weight=float(cfg.residual_score_weight),
            pair_margin_mode=str(cfg.residual_pair_margin_mode),
            pair_gamma=float(cfg.residual_pair_gamma),
            pair_adjacent_only=bool(cfg.residual_pair_adjacent_only),
            anchor_kl_weight=float(cfg.residual_anchor_kl_weight),
            anchor_topk=int(cfg.residual_anchor_topk),
            callback=callback,
            start_epoch=0,
            start_batch=0,
            shuffle_seed=shuffle_seed + 7777,
            epoch_offset=cfg.epochs,
            schedule_active=False,
        )

    def fit_sum_specialists(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        specialist_cfgs: Sequence[TrainConfig],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        """Train one adapter on the sum of specialist losses (combined-loss control)."""
        if len(prompts) != len(responses):
            raise ValueError("Prompts and responses must align")
        if not specialist_cfgs:
            raise ValueError("Need at least one specialist config")
        epochs = max(int(cfg.epochs) for cfg in specialist_cfgs)
        last_metrics: dict[str, float] = {}
        for epoch in range(start_epoch, epochs):
            order = list(range(len(prompts)))
            random.Random(shuffle_seed + epoch * 1009).shuffle(order)
            batch_index = 0
            for start in range(0, len(order), self.config.batch_size):
                if epoch == start_epoch and batch_index < start_batch:
                    batch_index += 1
                    continue
                indices = order[start : start + self.config.batch_size]
                batch_prompts = [prompts[index] for index in indices]
                batch_responses = [responses[index] for index in indices]
                encoded = self.backend.encode(batch_prompts)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                teacher = collate_responses(batch_responses, logits.device)
                parts = [kd_loss_from_train_config(cfg, logits, teacher) for cfg in specialist_cfgs]
                total = parts[0].total
                for part in parts[1:]:
                    total = total + part.total
                if not torch.isfinite(total):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                total.backward()
                params = self.backend.trainable_parameters()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in params):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
                self.optimizer.step()
                self.steps += 1
                last_metrics = {"total": float(total.detach().cpu())}
                for idx, part in enumerate(parts):
                    last_metrics[f"spec{idx}_total"] = float(part.total.detach().cpu())
                if callback:
                    callback(self.steps, last_metrics, epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0
        return last_metrics


@dataclass
class SPWRConfig:
    lr: float = 5e-4
    batch_size: int = 8
    # Paper describes a short winner correction; 3 epochs over a full fit-sized
    # batch re-trains FVCCD at 5× lr and was empirically destructive.
    epochs: int = 1
    temperature: float = 1.0
    lambda_abs: float = 1.0
    lambda_win: float = 0.1
    lambda_reg: float = 0.5
    tau: float = 1.0
    margin_min: float = 0.0
    # 0.5 nats saturates for almost every Top-k logprob margin.
    margin_max: float = 2.0
    grad_clip: float = 1.0
    # Must be explicit: bare AdamW defaults to weight_decay=0.01, which shrinks
    # the adapter toward the bare base (anti scale-preserving).
    weight_decay: float = 0.0


class SPWRTrainer:
    def __init__(self, backend: LanguageModelBackend, config: SPWRConfig):
        self.backend = backend
        self.config = config
        self.reference = {
            name: parameter.detach().clone()
            for name, parameter in backend.trainable_named_parameters()
        }
        self.optimizer = torch.optim.AdamW(
            backend.trainable_parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.steps = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "reference": {key: value.cpu() for key, value in self.reference.items()},
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.reference = {key: value.clone() for key, value in state["reference"].items()}
        self.steps = int(state.get("steps", 0))

    def regularizer(self) -> torch.Tensor:
        terms: list[torch.Tensor] = []
        for name, parameter in self.backend.trainable_named_parameters():
            terms.append((parameter - self.reference[name].to(parameter.device, parameter.dtype)).pow(2).sum())
        return torch.stack(terms).sum()

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        rng: random.Random | None = None,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        del rng
        last: dict[str, float] = {}
        for epoch in range(start_epoch, self.config.epochs):
            order = list(range(len(prompts)))
            random.Random(shuffle_seed + epoch * 1009).shuffle(order)
            batch_index = 0
            for start in range(0, len(order), self.config.batch_size):
                if epoch == start_epoch and batch_index < start_batch:
                    batch_index += 1
                    continue
                indices = order[start : start + self.config.batch_size]
                batch_prompts = [prompts[index] for index in indices]
                batch_responses = [responses[index] for index in indices]
                encoded = self.backend.encode(batch_prompts)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                teacher = collate_responses(batch_responses, logits.device)
                margins = torch.tensor(
                    [
                        response_margin(response, self.config.margin_min, self.config.margin_max)
                        for response in batch_responses
                    ],
                    device=logits.device,
                    dtype=logits.dtype,
                )
                absolute = fvccd_loss(logits, teacher, temperature=self.config.temperature)
                win = winner_loss(logits, teacher, margins=margins, tau=self.config.tau)
                reg = self.regularizer()
                total = (
                    self.config.lambda_abs * absolute
                    + self.config.lambda_win * win
                    + self.config.lambda_reg * reg
                )
                if not torch.isfinite(total):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                total.backward()
                params = self.backend.trainable_parameters()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in params):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
                self.optimizer.step()
                self.steps += 1
                last = {
                    "total": float(total.detach().cpu()),
                    "absolute": float(absolute.detach().cpu()),
                    "winner": float(win.detach().cpu()),
                    "regularizer": float(reg.detach().cpu()),
                }
                if callback:
                    callback(self.steps, last, epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0
        return last
