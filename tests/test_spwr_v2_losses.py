import torch

from lorasteer.attacks.common import TeacherBatch
from lorasteer.attacks.spwr_v2_losses import (
    censored_intruder_loss,
    finite_margin_loss,
    multi_negative_winner_loss,
    symmetric_kl,
)


def test_multi_negative_prefers_winner():
    # vocab=5; winner=1; negatives=2,3
    good = torch.tensor([[0.0, 3.0, 1.0, 0.5, -1.0]])
    bad = torch.tensor([[0.0, 0.5, 3.0, 2.0, -1.0]])
    winner = torch.tensor([1])
    neg = torch.tensor([[2, 3]])
    mask = torch.tensor([[True, True]])
    assert multi_negative_winner_loss(good, winner, neg, mask) < multi_negative_winner_loss(
        bad, winner, neg, mask
    )


def test_censored_pushes_intruders_below_boundary():
    # boundary token=1; intruder=2
    good = torch.tensor([[0.0, 2.0, 1.0]])
    bad = torch.tensor([[0.0, 1.0, 3.0]])
    boundary = torch.tensor([1])
    intr = torch.tensor([[2]])
    mask = torch.tensor([[True]])
    assert censored_intruder_loss(good, boundary, intr, mask) < censored_intruder_loss(
        bad, boundary, intr, mask
    )


def test_finite_margin_matches_victim_gaps():
    teacher = TeacherBatch(
        token_ids=torch.tensor([[1, 2, 3]]),
        scores=torch.tensor([[0.0, -0.5, -1.0]]),
        mask=torch.tensor([[True, True, True]]),
        winner_ids=torch.tensor([1]),
    )
    matched = torch.zeros(1, 8)
    matched[0, 1] = 0.0
    matched[0, 2] = -0.5
    matched[0, 3] = -1.0
    mismatched = matched.clone()
    mismatched[0, 2] = -2.0
    mismatched[0, 3] = -3.0
    assert finite_margin_loss(matched, teacher) < finite_margin_loss(mismatched, teacher)


def test_symmetric_kl_zero_when_equal():
    logits = torch.randn(2, 16)
    skl = symmetric_kl(logits, logits.clone(), temperature=2.0)
    assert torch.allclose(skl, torch.zeros_like(skl), atol=1e-5)
