from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch


@dataclass(frozen=True)
class SliceSpec:
    name: str
    start: int
    end: int
    shape: tuple[int, ...]


class ParameterVectorizer:
    def __init__(self, named_parameters: Sequence[tuple[str, torch.nn.Parameter]]):
        self.named_parameters = list(named_parameters)
        specs: list[SliceSpec] = []
        cursor = 0
        for name, parameter in self.named_parameters:
            size = parameter.numel()
            specs.append(SliceSpec(name=name, start=cursor, end=cursor + size, shape=tuple(parameter.shape)))
            cursor += size
        self.specs = specs
        self.total_numel = cursor

    @property
    def device(self) -> torch.device:
        if not self.named_parameters:
            return torch.device("cpu")
        return self.named_parameters[0][1].device

    @property
    def dtype(self) -> torch.dtype:
        if not self.named_parameters:
            return torch.float32
        return self.named_parameters[0][1].dtype

    def flatten(self, *, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> torch.Tensor:
        if not self.named_parameters:
            return torch.empty(0, dtype=dtype, device=device)
        return torch.cat([p.detach().reshape(-1).to(device=device, dtype=dtype) for _, p in self.named_parameters])

    def assign(self, vector: torch.Tensor) -> None:
        if vector.numel() != self.total_numel:
            raise ValueError(f"Expected {self.total_numel} values, got {vector.numel()}")
        with torch.no_grad():
            for (_, parameter), spec in zip(self.named_parameters, self.specs, strict=True):
                value = vector[spec.start : spec.end].view(spec.shape).to(parameter.device, parameter.dtype)
                parameter.copy_(value)

    def add_(self, vector: torch.Tensor, alpha: float = 1.0) -> None:
        if vector.numel() != self.total_numel:
            raise ValueError(f"Expected {self.total_numel} values, got {vector.numel()}")
        if not torch.isfinite(vector).all() or not math.isfinite(alpha):
            return
        with torch.no_grad():
            for (_, parameter), spec in zip(self.named_parameters, self.specs, strict=True):
                value = vector[spec.start : spec.end].view(spec.shape).to(parameter.device, parameter.dtype)
                parameter.add_(value, alpha=alpha)

    @contextmanager
    def perturb(self, vector: torch.Tensor, alpha: float) -> Iterator[None]:
        self.add_(vector, alpha=alpha)
        try:
            yield
        finally:
            self.add_(vector, alpha=-alpha)

    def random_direction(
        self,
        seed: int,
        *,
        distribution: str = "rademacher",
        normalize: bool = True,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        if distribution == "rademacher":
            direction = torch.randint(0, 2, (self.total_numel,), generator=generator, dtype=torch.int8)
            direction = direction.to(torch.float32).mul_(2).sub_(1)
        elif distribution == "gaussian":
            direction = torch.randn(self.total_numel, generator=generator, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported direction distribution: {distribution}")
        if normalize and direction.numel() > 0:
            direction.div_(direction.norm().clamp_min(1e-12))
        return direction.to(device)

    def diff_l2(self, reference: dict[str, torch.Tensor]) -> torch.Tensor:
        terms: list[torch.Tensor] = []
        for name, parameter in self.named_parameters:
            if name not in reference:
                raise KeyError(name)
            terms.append((parameter - reference[name].to(parameter.device, parameter.dtype)).pow(2).sum())
        return torch.stack(terms).sum() if terms else torch.tensor(0.0, device=self.device)
