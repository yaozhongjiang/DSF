import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from lorasteer.models.hf_backend import _last_token_positions  # noqa: E402


def test_left_padding_points_at_final_column():
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 1]])
    assert _last_token_positions(mask).tolist() == [4, 4, 4]


def test_right_padding_points_at_last_real_token():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    assert _last_token_positions(mask).tolist() == [2, 4, 0]
