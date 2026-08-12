import torch

from lorasteer.attacks.common import TeacherBatch
from lorasteer.attacks.spwr_rc_losses import (
    coarse_kl_loss,
    membership_gap,
    membership_repair_loss,
    top1_gap,
    winner_repair_loss,
)


def _teacher() -> TeacherBatch:
    # Global-ish logprobs summing to < 1
    return TeacherBatch(
        token_ids=torch.tensor([[1, 2, 3]]),
        scores=torch.tensor([[-0.5, -1.0, -1.5]]),
        mask=torch.tensor([[True, True, True]]),
        winner_ids=torch.tensor([1]),
    )


def test_coarse_kl_mode_g_finite():
    teacher = TeacherBatch(
        token_ids=torch.tensor([[1, 2, 3]]),
        scores=torch.tensor([[-0.9163, -1.6094, -2.3026]]),  # ≈0.4+0.2+0.1
        mask=torch.tensor([[True, True, True]]),
        winner_ids=torch.tensor([1]),
    )
    logits = torch.randn(1, 16)
    loss = coarse_kl_loss(logits, teacher, mode="G")
    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_coarse_kl_mode_g_overflow_scores_finite():
    # Mass > 1 should not produce NaN after rescale.
    teacher = _teacher()
    logits = torch.randn(1, 16)
    loss = coarse_kl_loss(logits, teacher, mode="G")
    assert torch.isfinite(loss)


def test_coarse_kl_mode_l_finite():
    teacher = _teacher()
    logits = torch.randn(1, 16)
    loss = coarse_kl_loss(logits, teacher, mode="L")
    assert torch.isfinite(loss)


def test_winner_repair_only_on_errors():
    teacher = _teacher()
    logits = torch.zeros(1, 8)
    logits[0, 1] = 3.0
    ok = winner_repair_loss(logits, teacher, torch.tensor([False]), margin_max=0.3)
    bad = winner_repair_loss(logits, teacher, torch.tensor([True]), margin_max=0.3)
    assert float(ok) == 0.0
    assert float(bad) >= 0.0


def test_top1_gap_positive_when_winner_leads():
    logits = torch.tensor([[0.0, 2.0, 1.0]])
    gap = top1_gap(logits, torch.tensor([1]))
    assert float(gap[0]) > 0


def test_membership_repair_pushes_missing():
    logits_good = torch.tensor([[0.0, 3.0, 2.5, 2.4, 0.0, 0.0, 0.0, 0.0]])
    logits_bad = torch.tensor([[0.0, 3.0, 2.5, 0.1, 2.4, 2.3, 2.2, 2.1]])
    missing = torch.tensor([[3]])
    mask = torch.tensor([[True]])
    assert membership_repair_loss(logits_good, missing, mask, k=3) < membership_repair_loss(
        logits_bad, missing, mask, k=3
    )


def test_membership_gap_shape():
    logits = torch.randn(2, 16)
    gap = membership_gap(logits, torch.tensor([3, 5]), k=5)
    assert gap.shape == (2,)
