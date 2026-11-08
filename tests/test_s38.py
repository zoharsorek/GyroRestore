"""Independent references for §38 reachability and branch diagnostics."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s38_one_frame import agrees, branch_norms, exact_bias  # noqa: E402


def test_exact_bias_reaches_interior_targets_and_rejects_boundary():
    targets = torch.tensor([-2.9, -0.5, 0.0, 1.2, 2.9], dtype=torch.float64)
    torch.testing.assert_close(3 * torch.tanh(exact_bias(targets) / 3), targets)
    with pytest.raises(ValueError):
        exact_bias(torch.tensor([3.0]))


def test_branch_norms_match_analytic_linear_derivatives():
    head = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Linear(1, 1))
    loss = head[0](torch.tensor([[3.0, 4.0]])).sum()
    norms = branch_norms(loss, head)
    assert norms["0"]["norm"] == pytest.approx(26**0.5)
    assert norms["1"]["disconnected_tensors"] == 2
    assert norms["1"]["norm"] == 0
    assert all(p.grad is None for p in head.parameters())
    assert agrees(0, 1e-6)
    assert agrees(1, 1.02)
    assert not agrees(1, -1)
