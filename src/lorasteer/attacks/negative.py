from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from lorasteer.models.interfaces import LanguageModelBackend
from lorasteer.oracle.types import OracleResponse

from .common import collate_responses, response_margin
from .losses import gather_candidate_logits, winner_loss


@dataclass
class ResidualRefinementConfig:
    lr: float = 5e-4
    batch_size: int = 8
    epochs: int = 3
    lambda_residual: float = 1.0
    lambda_winner: float = 0.0
    lambda_boundary: float = 0.0
    lambda_base_anchor: float = 0.0
    lambda_reg: float = 0.0
    use_gain: bool = False
    gain_min: float = 0.5
    gain_max: float = 1.8
    anchor_tokens: int = 256
    tau: float = 1.0
    freeze_adapter: bool = False


class ResidualRefinementTrainer:
    """Mechanism-diagnostic candidate-residual variants from Appendix D.

    Gain is a globally foldable output-delta gate. The original research code may use
    finer layerwise gates; this implementation keeps the same failure mechanism while
    remaining backend-independent.
    """

    def __init__(self, backend: LanguageModelBackend, config: ResidualRefinementConfig):
        self.backend = backend
        self.config = config
        self.reference = {
            name: parameter.detach().clone()
            for name, parameter in backend.trainable_named_parameters()
        }
        self.gamma = torch.nn.Parameter(torch.tensor(1.0, device=backend.device)) if config.use_gain else None
        parameters = ([] if config.freeze_adapter else list(backend.trainable_parameters())) + ([] if self.gamma is None else [self.gamma])
        if not parameters:
            raise ValueError("Residual refinement has no trainable parameters")
        self.optimizer = torch.optim.AdamW(parameters, lr=config.lr)
        self.steps = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "reference": {key: value.cpu() for key, value in self.reference.items()},
            "gamma": None if self.gamma is None else self.gamma.detach().cpu(),
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.reference = {key: value.clone() for key, value in state["reference"].items()}
        if self.gamma is not None and state.get("gamma") is not None:
            self.gamma.data.copy_(state["gamma"].to(self.gamma.device))
        self.steps = int(state.get("steps", 0))

    def _parameter_reg(self) -> torch.Tensor:
        terms = []
        for name, parameter in self.backend.trainable_named_parameters():
            terms.append((parameter - self.reference[name].to(parameter.device, parameter.dtype)).pow(2).sum())
        return torch.stack(terms).sum()

    def _effective_logits(self, proxy_logits: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        if self.gamma is None:
            return proxy_logits
        return base_logits + self.gamma * (proxy_logits - base_logits)

    def fit(
        self,
        prompts: Sequence[str],
        responses: Sequence[OracleResponse],
        callback: Callable[[int, dict[str, float], int, int], None] | None = None,
        start_epoch: int = 0,
        start_batch: int = 0,
        shuffle_seed: int = 0,
    ) -> dict[str, float]:
        last: dict[str, float] = {}
        for epoch in range(start_epoch, self.config.epochs):
            order = list(range(len(prompts)))
            import random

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
                proxy_logits = self.backend.next_token_logits(encoded, no_grad=False).float()
                with self.backend.adapter_disabled():
                    base_logits = self.backend.next_token_logits(encoded, no_grad=True).float()
                effective = self._effective_logits(proxy_logits, base_logits)
                teacher = collate_responses(batch_responses, effective.device)
                candidate_proxy = gather_candidate_logits(effective, teacher)
                candidate_base = gather_candidate_logits(base_logits, teacher)
                proxy_residual = candidate_proxy - candidate_base
                teacher_residual = teacher.scores - torch.log_softmax(base_logits, dim=-1).gather(1, teacher.token_ids)
                denom = teacher.mask.sum(-1, keepdim=True).clamp_min(1)
                proxy_residual = proxy_residual - (proxy_residual * teacher.mask).sum(-1, keepdim=True) / denom
                teacher_residual = teacher_residual - (teacher_residual * teacher.mask).sum(-1, keepdim=True) / denom
                residual = ((proxy_residual - teacher_residual).pow(2) * teacher.mask).sum(-1).div(denom.squeeze(-1)).mean()

                margins = torch.tensor(
                    [response_margin(response) for response in batch_responses],
                    device=effective.device,
                )
                win = winner_loss(effective, teacher, margins=margins, tau=self.config.tau)

                # Boundary proxy: penalize victim candidates below the proxy's k-th exposed candidate.
                candidate_sorted = candidate_proxy.masked_fill(~teacher.mask, -torch.inf)
                threshold = candidate_sorted.topk(k=max(1, min(10, candidate_sorted.shape[1])), dim=-1).values[:, -1]
                boundary = torch.relu(threshold.unsqueeze(1) - candidate_proxy).masked_fill(~teacher.mask, 0).mean()

                if self.config.anchor_tokens > 0:
                    generator = torch.Generator(device="cpu").manual_seed(shuffle_seed + self.steps)
                    sample_ids = torch.randint(
                        0,
                        effective.shape[-1],
                        (effective.shape[0], min(self.config.anchor_tokens, effective.shape[-1])),
                        generator=generator,
                        device="cpu",
                    ).to(effective.device)
                    anchor = (
                        effective.gather(1, sample_ids) - base_logits.gather(1, sample_ids)
                    ).pow(2).mean()
                else:
                    anchor = effective.sum() * 0.0
                reg = self._parameter_reg()
                total = (
                    self.config.lambda_residual * residual
                    + self.config.lambda_winner * win
                    + self.config.lambda_boundary * boundary
                    + self.config.lambda_base_anchor * anchor
                    + self.config.lambda_reg * reg
                )
                self.optimizer.zero_grad(set_to_none=True)
                for parameter in self.backend.trainable_parameters():
                    parameter.grad = None
                total.backward()
                self.optimizer.step()
                if self.gamma is not None:
                    self.gamma.data.clamp_(self.config.gain_min, self.config.gain_max)
                self.steps += 1
                last = {
                    "total": float(total.detach().cpu()),
                    "residual": float(residual.detach().cpu()),
                    "winner": float(win.detach().cpu()),
                    "boundary": float(boundary.detach().cpu()),
                    "base_anchor": float(anchor.detach().cpu()),
                    "regularizer": float(reg.detach().cpu()),
                    "gamma": 1.0 if self.gamma is None else float(self.gamma.detach().cpu()),
                }
                if callback:
                    callback(self.steps, last, epoch, batch_index + 1)
                batch_index += 1
            start_batch = 0
        self.fold_gain()
        return last

    def fold_gain(self) -> None:
        if self.gamma is None:
            return
        value = float(self.gamma.detach().cpu())
        with torch.no_grad():
            for name, parameter in self.backend.trainable_named_parameters():
                if "lora_B" in name or name.endswith("lora_B"):
                    parameter.mul_(value)
        self.gamma.data.fill_(1.0)
