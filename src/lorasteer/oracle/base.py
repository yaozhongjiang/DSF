from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from .types import OracleResponse


class ScoreOracle(ABC):
    @abstractmethod
    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        raise NotImplementedError

    @property
    def calls(self) -> int:
        return 0
