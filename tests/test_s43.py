"""Timing supervision excludes all other target/output entries."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s43_timing_control import timing_loss  # noqa: E402


def test_timing_loss_has_exact_scalar_reference_and_only_timing_gradient():
    pred = torch.tensor([[1.0] * 10, [3.0] * 10], requires_grad=True)
    target = torch.zeros_like(pred)
    target[:, 1:] = 100
    loss = timing_loss(pred, target)
    assert loss == 5
    loss.backward()
    torch.testing.assert_close(pred.grad[:, 0], torch.tensor([1.0, 3.0]))
    assert torch.count_nonzero(pred.grad[:, 1:]) == 0
