import torch

from lorasteer.attacks.common import TeacherBatch
from lorasteer.attacks.losses import fvccd_loss, pairwise_rank_loss, winner_loss


def teacher() -> TeacherBatch:
    return TeacherBatch(
        token_ids=torch.tensor([[1, 2, 3]]),
        scores=torch.tensor([[-0.1, -0.3, -1.0]]),
        mask=torch.tensor([[True, True, True]]),
        winner_ids=torch.tensor([1]),
    )


def test_fvccd_has_gradient():
    logits = torch.randn(1, 8, requires_grad=True)
    loss = fvccd_loss(logits, teacher())
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None


def test_pairwise_prefers_correct_order():
    good = torch.tensor([[0.0, 3.0, 2.0, 1.0]])
    bad = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    assert pairwise_rank_loss(good, teacher()) < pairwise_rank_loss(bad, teacher())


def test_winner_loss_prefers_teacher_winner():
    good = torch.tensor([[0.0, 3.0, 1.0, 0.5]])
    bad = torch.tensor([[0.0, 1.0, 3.0, 0.5]])
    margins = torch.tensor([0.2])
    assert winner_loss(good, teacher(), margins) < winner_loss(bad, teacher(), margins)
