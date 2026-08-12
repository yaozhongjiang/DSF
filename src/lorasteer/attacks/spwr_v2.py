"""SPWR-v2: scale-preserving winner-set refinement trainer."""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn.functional as F

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import collate_responses
from .losses import fvccd_loss
from .spwr_v2_losses import (
    censored_intruder_loss,
    estimate_margin_temperature,
    finite_margin_loss,
    multi_negative_winner_loss,
    symmetric_kl,
)


@dataclass
class SPWRV2Config:
    lr: float = 1e-4
    batch_size: int = 8
    # Local optimizer budget over the full cache (probe+fit+target).
    epochs: int = 2
    temperature: float = 1.0  # FVCCD distill temperature T_d
    trust_temperature: float = 2.0  # T_tr for SKL
    grad_clip: float = 1.0
    weight_decay: float = 0.0

    # Candidate / negative construction
    candidate_union_m: int = 32
    hard_negatives_s: int = 8
    negative_refresh_r: int = 20
    censor_xi: float = 0.0

    # Repair-weight thresholds
    gamma_g: float = 0.05
    tau_g: float = 0.1
    gamma_q: float = 0.1
    tau_q: float = 0.05

    # Loss temperatures / weights
    tau_w: float = 0.3
    tau_c: float = 0.4
    tau_m: float = 0.3
    delta_m: float = 0.2
    lambda_w: float = 0.10
    lambda_c: float = 0.05
    lambda_m: float = 0.10
    lambda_p: float = 1e-6
    omega_0: float = 0.10

    # Trust region / dual
    epsilon_kl: float = 0.01
    eta_lambda: float = 5e-4
    lambda_max: float = 10.0
    beta_g: float = 0.95
    beta_theta: float = 0.99
    init_lambda_kl: float = 0.0

    # Stage fractions of local optimizer steps
    stage_a_fraction: float = 0.55
    stage_b_fraction: float = 0.35
    # remainder → stage C
    stage_c_lr_scale: float = 0.1
    stage_c_repair_scale: float = 0.25
    repair_batch_fraction: float = 0.25  # Stage B: ~1/4 high-a_x repair batches

    # Frozen after Stage A (0 = estimate from transcript)
    temperature_p: float = 0.0


class SPWRV2Trainer:
    """All-cache replay SPWR-v2 with EMA selection and function-space trust region."""

    def __init__(self, backend: LanguageModelBackend, config: SPWRV2Config):
        self.backend = backend
        self.config = config
        self.reference = {
            name: parameter.detach().clone()
            for name, parameter in backend.trainable_named_parameters()
        }
        self.ema = {
            name: parameter.detach().clone()
            for name, parameter in backend.trainable_named_parameters()
        }
        self.optimizer = torch.optim.AdamW(
            backend.trainable_parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.steps = 0
        self.lambda_kl = float(config.init_lambda_kl)
        self.bar_g = 0.0
        self.temperature_p = float(config.temperature_p) if config.temperature_p > 0 else 1.0
        self._temperature_frozen = config.temperature_p > 0
        self._hard_neg: dict[int, torch.Tensor] = {}
        self._intruders: dict[int, torch.Tensor] = {}
        self._repair_w: dict[int, float] = {}
        self._freeze_negatives = False
        self._stage = "A"
        self._base_lr = float(config.lr)

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "reference": {k: v.cpu() for k, v in self.reference.items()},
            "ema": {k: v.cpu() for k, v in self.ema.items()},
            "steps": self.steps,
            "lambda_kl": self.lambda_kl,
            "bar_g": self.bar_g,
            "temperature_p": self.temperature_p,
            "temperature_frozen": self._temperature_frozen,
            "stage": self._stage,
            "freeze_negatives": self._freeze_negatives,
            "base_lr": self._base_lr,
            "hard_neg": {int(k): v.cpu() for k, v in self._hard_neg.items()},
            "intruders": {int(k): v.cpu() for k, v in self._intruders.items()},
            "repair_w": {int(k): float(v) for k, v in self._repair_w.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.reference = {k: v.clone() for k, v in state["reference"].items()}
        self.ema = {k: v.clone() for k, v in state.get("ema", state["reference"]).items()}
        self.steps = int(state.get("steps", 0))
        self.lambda_kl = float(state.get("lambda_kl", self.config.init_lambda_kl))
        self.bar_g = float(state.get("bar_g", 0.0))
        self.temperature_p = float(state.get("temperature_p", 1.0))
        self._temperature_frozen = bool(state.get("temperature_frozen", False))
        self._stage = str(state.get("stage", "A"))
        self._freeze_negatives = bool(state.get("freeze_negatives", False))
        self._base_lr = float(state.get("base_lr", self.config.lr))
        self._hard_neg = {int(k): v.clone() for k, v in state.get("hard_neg", {}).items()}
        self._intruders = {int(k): v.clone() for k, v in state.get("intruders", {}).items()}
        self._repair_w = {int(k): float(v) for k, v in state.get("repair_w", {}).items()}

    @contextmanager
    def _params_from(self, snapshot: dict[str, torch.Tensor]) -> Iterator[None]:
        named = list(self.backend.trainable_named_parameters())
        saved = {name: parameter.detach().clone() for name, parameter in named}
        try:
            for name, parameter in named:
                parameter.data.copy_(snapshot[name].to(parameter.device, dtype=parameter.dtype))
            yield
        finally:
            for name, parameter in named:
                parameter.data.copy_(saved[name])

    def _parameter_reg(self) -> torch.Tensor:
        terms = []
        for name, parameter in self.backend.trainable_named_parameters():
            ref = self.reference[name].to(parameter.device, dtype=parameter.dtype)
            terms.append((parameter - ref).pow(2).sum())
        return torch.stack(terms).sum()

    def _update_ema(self) -> None:
        beta = self.config.beta_theta
        for name, parameter in self.backend.trainable_named_parameters():
            ema = self.ema[name].to(parameter.device, dtype=parameter.dtype)
            ema.mul_(beta).add_(parameter.detach(), alpha=1.0 - beta)
            self.ema[name] = ema.detach().clone()

    def _snapshot_reference(self) -> None:
        self.reference = {
            name: parameter.detach().clone()
            for name, parameter in self.backend.trainable_named_parameters()
        }
        # Align EMA to the new FVCCD checkpoint.
        self.ema = {name: value.clone() for name, value in self.reference.items()}

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _refresh_selection(
        self,
        indices: Sequence[int],
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        ema_logits: torch.Tensor,
        adv_logits: torch.Tensor,
    ) -> None:
        cfg = self.config
        teacher = collate_responses(responses, ema_logits.device)
        top_k = teacher.mask.sum(dim=1)
        vocab = ema_logits.shape[-1]
        m = min(cfg.candidate_union_m, vocab)
        s = cfg.hard_negatives_s
        ema_top = torch.topk(ema_logits, k=m, dim=-1).indices
        adv_top = torch.topk(adv_logits, k=m, dim=-1).indices
        for row, index in enumerate(indices):
            if self._freeze_negatives and index in self._hard_neg:
                continue
            valid = teacher.mask[row]
            victim_ids = teacher.token_ids[row, valid]
            winner = int(teacher.winner_ids[row].item())
            boundary = int(victim_ids[-1].item()) if victim_ids.numel() else winner
            # Union H_x
            union = torch.unique(
                torch.cat([victim_ids, ema_top[row], adv_top[row]], dim=0)
            )
            # Hard negatives: top-s by ema gap vs winner
            gaps = ema_logits[row, union] - ema_logits[row, winner]
            # exclude winner
            keep = union != winner
            union_k = union[keep]
            gaps_k = gaps[keep]
            if union_k.numel() == 0:
                self._hard_neg[index] = torch.empty(0, dtype=torch.long)
            else:
                take = min(s, int(union_k.numel()))
                chosen = torch.topk(gaps_k, k=take).indices
                self._hard_neg[index] = union_k[chosen].detach().cpu()
            # Intruders: EMA Top-M minus victim set
            victim_set = set(int(t) for t in victim_ids.tolist())
            intr = [int(t) for t in ema_top[row].tolist() if int(t) not in victim_set]
            self._intruders[index] = torch.tensor(intr, dtype=torch.long)
            # Repair weight a_x from EMA
            if union_k.numel():
                g_x = float((ema_logits[row, winner] - ema_logits[row, union_k].max()).item())
            else:
                g_x = float(ema_logits[row, winner].item())
            k_x = max(int(top_k[row].item()), 1)
            intr_rate = len(intr) / float(k_x)
            s_g = torch.sigmoid(torch.tensor((cfg.gamma_g - g_x) / max(cfg.tau_g, 1e-6)))
            s_q = torch.sigmoid(torch.tensor((intr_rate - cfg.gamma_q) / max(cfg.tau_q, 1e-6)))
            a_x = 1.0 - float((1.0 - s_g) * (1.0 - s_q))
            self._repair_w[index] = max(0.0, min(1.0, a_x))

    def _pad_ids(
        self,
        indices: Sequence[int],
        store: dict[int, torch.Tensor],
        device: torch.device,
        width_cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [store.get(int(i), torch.empty(0, dtype=torch.long)) for i in indices]
        width = min(width_cap, max((r.numel() for r in rows), default=0))
        if width == 0:
            empty = torch.zeros(len(indices), 0, dtype=torch.long, device=device)
            return empty, empty.bool()
        ids = torch.zeros(len(indices), width, dtype=torch.long, device=device)
        mask = torch.zeros(len(indices), width, dtype=torch.bool, device=device)
        for row, tensor in enumerate(rows):
            n = min(width, int(tensor.numel()))
            if n:
                ids[row, :n] = tensor[:n].to(device)
                mask[row, :n] = True
        return ids, mask

    def _sample_batch_indices(
        self,
        n: int,
        batch_size: int,
        rng: random.Random,
        stage: str,
    ) -> list[int]:
        if n == 0:
            return []
        if stage != "B" or not self._repair_w:
            return rng.sample(range(n), k=min(batch_size, n)) if n >= batch_size else list(range(n))
        # Stage B: with prob repair_batch_fraction sample high-a_x; else broad/protect.
        if rng.random() < self.config.repair_batch_fraction:
            weights = [max(self._repair_w.get(i, 0.0), 1e-3) for i in range(n)]
        else:
            # protect / broad: prefer low repair weight but keep mass on all
            weights = [max(1.0 - self._repair_w.get(i, 0.0), 0.05) for i in range(n)]
        # Weighted sampling without replacement
        chosen: list[int] = []
        pool = list(range(n))
        pool_w = list(weights)
        for _ in range(min(batch_size, n)):
            total = sum(pool_w)
            pick = rng.random() * total
            acc = 0.0
            for j, w in enumerate(pool_w):
                acc += w
                if acc >= pick:
                    chosen.append(pool[j])
                    del pool[j]
                    del pool_w[j]
                    break
        return chosen

    def _resolve_stage(self, total_steps: int) -> str:
        if total_steps <= 0:
            return "C"
        a_end = int(total_steps * self.config.stage_a_fraction)
        b_end = a_end + int(total_steps * self.config.stage_b_fraction)
        if self.steps < a_end:
            return "A"
        if self.steps < b_end:
            return "B"
        return "C"

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        *,
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        if len(prompts) != len(responses):
            raise ValueError("Prompts and responses must align")
        n = len(prompts)
        batches_per_epoch = max(1, math.ceil(n / self.config.batch_size))
        total_steps = self.config.epochs * batches_per_epoch
        last: dict[str, float] = {}
        rng = random.Random(shuffle_seed)

        # Resume: skip completed steps via epoch/batch cursors as in other trainers.
        for epoch in range(start_epoch, self.config.epochs):
            batch_index = 0
            # Pre-shuffle an order for Stage A (uniform); Stage B uses weighted sampler.
            order = list(range(n))
            random.Random(shuffle_seed + epoch * 1009).shuffle(order)
            cursor = 0
            while batch_index < batches_per_epoch:
                if epoch == start_epoch and batch_index < start_batch:
                    batch_index += 1
                    cursor += self.config.batch_size
                    continue

                stage = self._resolve_stage(total_steps)
                if stage != self._stage:
                    if self._stage == "A" and stage in {"B", "C"}:
                        # End of FVCCD warm-up: freeze θ_adv and estimate T_p.
                        self._snapshot_reference()
                        if not self._temperature_frozen:
                            self._estimate_tp(prompts, responses, max_batches=8)
                            self._temperature_frozen = True
                    if stage == "C":
                        self._set_lr(self._base_lr * self.config.stage_c_lr_scale)
                        self._freeze_negatives = True
                    self._stage = stage

                if stage == "A":
                    indices = order[cursor : cursor + self.config.batch_size]
                    if not indices:
                        # wrap
                        cursor = 0
                        indices = order[: self.config.batch_size]
                    cursor += self.config.batch_size
                else:
                    indices = self._sample_batch_indices(n, self.config.batch_size, rng, stage)

                batch_prompts = [prompts[i] for i in indices]
                batch_responses = [responses[i] for i in indices]
                encoded = self.backend.encode(batch_prompts)
                logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                teacher = collate_responses(batch_responses, logits.device)

                # EMA + reference forwards for selection / SKL (no grad).
                need_refresh = (
                    not self._freeze_negatives
                    and (self.steps % max(self.config.negative_refresh_r, 1) == 0 or any(i not in self._hard_neg for i in indices))
                )
                with torch.no_grad():
                    with self._params_from(self.ema):
                        ema_logits = self.backend.next_token_logits(encoded, no_grad=True).float()
                    with self._params_from(self.reference):
                        adv_logits = self.backend.next_token_logits(encoded, no_grad=True).float()
                if need_refresh or any(i not in self._repair_w for i in indices):
                    self._refresh_selection(indices, batch_prompts, batch_responses, ema_logits, adv_logits)

                fd = fvccd_loss(logits, teacher, temperature=self.config.temperature)
                stage_id = {"A": 0.0, "B": 1.0, "C": 2.0}[stage]
                metrics: dict[str, float] = {"fd": float(fd.detach().cpu()), "stage_id": stage_id}
                g_val: float | None = None

                if stage == "A":
                    total = fd
                else:
                    neg_ids, neg_mask = self._pad_ids(
                        indices, self._hard_neg, logits.device, self.config.hard_negatives_s
                    )
                    intr_ids, intr_mask = self._pad_ids(
                        indices, self._intruders, logits.device, self.config.candidate_union_m
                    )
                    winner_ids = teacher.winner_ids
                    # boundary = last returned candidate
                    lengths = teacher.mask.sum(dim=1).clamp_min(1) - 1
                    boundary_ids = teacher.token_ids[torch.arange(len(indices), device=logits.device), lengths]

                    l_win = multi_negative_winner_loss(
                        logits, winner_ids, neg_ids, neg_mask, tau_w=self.config.tau_w
                    )
                    l_cens = censored_intruder_loss(
                        logits,
                        boundary_ids,
                        intr_ids,
                        intr_mask,
                        tau_c=self.config.tau_c,
                        xi=self.config.censor_xi,
                    )
                    l_margin = finite_margin_loss(
                        logits,
                        teacher,
                        temperature_p=self.temperature_p,
                        tau_m=self.config.tau_m,
                        delta_m=self.config.delta_m,
                    )
                    a_vals = torch.tensor(
                        [self._repair_w.get(int(i), 0.0) for i in indices],
                        device=logits.device,
                        dtype=logits.dtype,
                    )
                    a_vals = a_vals.detach()
                    repair_scale = 1.0 if stage == "B" else self.config.stage_c_repair_scale
                    repair = self.config.lambda_w * l_win + self.config.lambda_c * l_cens + self.config.lambda_m * l_margin
                    # Apply selective repair as mean(a_x * row_losses) ≈ mean(a) * batch_mean when losses are batch-reduced.
                    # Exact per-row weighting would need unreduced losses; use mean(a) gate as stable surrogate.
                    a_mean = float(a_vals.mean().item())
                    gated_repair = (a_vals.mean() * repair) * repair_scale

                    skl_rows = symmetric_kl(logits, adv_logits, temperature=self.config.trust_temperature)
                    omega = self.config.omega_0 + (1.0 - a_vals)
                    g_stat = (omega * skl_rows).sum() / omega.sum().clamp_min(1e-8)
                    reg = self._parameter_reg()
                    total = fd + gated_repair + self.lambda_kl * (g_stat - self.config.epsilon_kl) + self.config.lambda_p * reg
                    g_val = float(g_stat.detach().cpu())
                    metrics.update(
                        {
                            "win": float(l_win.detach().cpu()),
                            "cens": float(l_cens.detach().cpu()),
                            "margin": float(l_margin.detach().cpu()),
                            "repair": float(repair.detach().cpu()),
                            "a_mean": a_mean,
                            "g_stat": g_val,
                            "lambda_kl": float(self.lambda_kl),
                            "reg": float(reg.detach().cpu()),
                            "temperature_p": float(self.temperature_p),
                        }
                    )

                if not torch.isfinite(total):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue

                self.optimizer.zero_grad(set_to_none=True)
                total.backward()
                params = self.backend.trainable_parameters()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_index += 1
                    continue
                torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip)
                self.optimizer.step()
                self._update_ema()
                self.steps += 1

                if stage in {"B", "C"} and g_val is not None:
                    self.bar_g = self.config.beta_g * self.bar_g + (1.0 - self.config.beta_g) * g_val
                    eta = self.config.eta_lambda if stage == "B" else self.config.eta_lambda * 0.1
                    self.lambda_kl = float(
                        max(0.0, min(self.config.lambda_max, self.lambda_kl + eta * (self.bar_g - self.config.epsilon_kl)))
                    )

                last = {"total": float(total.detach().cpu()), **metrics}
                if callback:
                    callback(self.steps, last, epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0
        return last

    def _estimate_tp(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        max_batches: int = 8,
    ) -> None:
        ratios: list[float] = []
        with torch.no_grad():
            for start in range(0, min(len(prompts), max_batches * self.config.batch_size), self.config.batch_size):
                batch_p = prompts[start : start + self.config.batch_size]
                batch_r = responses[start : start + self.config.batch_size]
                encoded = self.backend.encode(batch_p)
                logits = self.backend.next_token_logits(encoded, no_grad=True).float()
                teacher = collate_responses(batch_r, logits.device)
                ratios.append(estimate_margin_temperature(logits, teacher))
        if ratios:
            self.temperature_p = float(sorted(ratios)[len(ratios) // 2])
