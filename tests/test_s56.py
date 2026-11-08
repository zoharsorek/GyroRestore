"""Pilot loss uses fixed pixels; failed solver steps cannot be accepted."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s56_dual_pma as run  # noqa: E402


def test_fixed_mask_loss_does_not_reward_invalid_or_border_pixels():
    shape = (132, 134)
    item = dict(
        valid=torch.ones(1, *shape), tile_ok=torch.ones(shape), sharp=torch.zeros(3, *shape)
    )
    item["valid"][0, 65, 65] = 0
    item["tile_ok"][66, 66] = 0
    result = dict(final=torch.full((1, 3, *shape), 100.0))
    mask = run.loss_mask(item)
    assert int(mask.sum()) == 4 * 6 - 2
    result["final"][0, :, mask] = 0.25
    assert run.image_loss(result, item) == 0.25
    item["tile_ok"].zero_()
    with pytest.raises(AssertionError):
        run.image_loss(result, item)


def test_rejects_failed_forward_or_backward_before_optimizer_step():
    good = dict(forward_converged=True, refine_converged=True, adjoint_converged=True)
    run.check_stats(good)
    run.check_stats(good, backward=True)
    for key in good:
        with pytest.raises(RuntimeError, match="no optimizer update"):
            run.check_stats(good | {key: False}, backward=True)
