import numpy as np

from lorasteer.defenses.static import StaticDefenseConfig, StaticDefenseOracle
from lorasteer.oracle.types import OracleResponse


class _FakeOracle:
    def __init__(self):
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def query(self, prompts, *, logical_ids=None):
        del logical_ids
        self._calls += len(prompts)
        return [
            OracleResponse(
                prompt=prompt,
                token_ids=np.asarray([9, 3, 7], dtype=np.int64),
                scores=np.asarray([-0.1, -1.2, -2.4], dtype=np.float32),
                winner_id=9,
                generated_text="win",
            )
            for prompt in prompts
        ]


def test_ids_only_drops_score_order():
    wrapped = StaticDefenseOracle(_FakeOracle(), StaticDefenseConfig(kind="ids_only"))
    out = wrapped.query(["hello"])[0]
    assert list(out.token_ids) == [3, 7, 9]
    assert np.allclose(out.scores, 0.0)
    assert out.winner_id == 3


def test_text_only_keeps_winner_token():
    wrapped = StaticDefenseOracle(_FakeOracle(), StaticDefenseConfig(kind="text_only"))
    out = wrapped.query(["hello"])[0]
    assert list(out.token_ids) == [9]
    assert np.allclose(out.scores, 0.0)
    assert out.winner_id == 9
