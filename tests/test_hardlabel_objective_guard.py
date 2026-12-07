"""Hard-label / text_only must not silently train with candidate_kd."""

from __future__ import annotations

import numpy as np
import pytest

from lorasteer.attacks.controller import _assert_objective_has_signal
from lorasteer.oracle.types import OracleResponse


def _resp(width: int) -> OracleResponse:
    ids = np.arange(1, width + 1, dtype=np.int64)
    scores = np.linspace(0.0, -1.0, width, dtype=np.float32)
    return OracleResponse(
        prompt="p",
        token_ids=ids,
        scores=scores,
        winner_id=int(ids[0]),
        generated_text="x",
    )


def test_candidate_kd_single_candidate_raises():
    with pytest.raises(ValueError, match="zero gradient"):
        _assert_objective_has_signal("candidate_kd", [_resp(1), _resp(1)])


def test_fvccd_hardlabel_ok():
    _assert_objective_has_signal("fvccd", [_resp(1)])


def test_candidate_kd_topk_ok():
    _assert_objective_has_signal("candidate_kd", [_resp(10)])
