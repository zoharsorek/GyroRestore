"""Coarse PMA geometry preserves pixel units and gradients."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s47_joint_native import coarse_sets  # noqa: E402


def test_coarse_sets_translation_and_gradient():
    offset = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    h = torch.eye(3, dtype=torch.float64)[None].repeat(3, 1, 1)
    h[:, 0, 2] = offset
    h[:, 1, 2] = -3
    result = coarse_sets(h)
    assert result.shape == (144, 3, 2)
    torch.testing.assert_close(result[..., 0], torch.full((144, 3), 2.5, dtype=torch.float64))
    torch.testing.assert_close(result[..., 1], torch.full((144, 3), -3.0, dtype=torch.float64))
    result[..., 0].mean().backward()
    torch.testing.assert_close(offset.grad, torch.tensor(1.0, dtype=torch.float64))


def test_balanced_sampler_does_not_overweight_cached_draws():
    from s47_joint_native import balanced_order

    items = [{"case": 1}] * 5 + [{"case": 2}] + [{"case": 3}] * 2
    indices = balanced_order(items, 30)
    assert indices == balanced_order(items, 30)
    for start in range(0, 30, 3):
        assert {items[i]["case"] for i in indices[start : start + 3]} == {1, 2, 3}
