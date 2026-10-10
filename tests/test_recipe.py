import os

import pytest
import torch

from gyrorestore import recipe
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur

K = torch.tensor([[300.0, 0, 40], [0, 300.0, 30], [0, 0, 1]], dtype=torch.float64)
SHAPE = (60, 80)


def gyro_batch(batch=3, samples=11):
    """S-like windows: uneven 4.76 ms steps, smooth rates up to about 1 rad/s."""
    times = torch.cumsum(0.00476 + 0.0002 * torch.rand(batch, samples, dtype=torch.float64), 1)
    times = times - times[:, :1]
    phase = torch.rand(batch, 1, 3, dtype=torch.float64) * 6
    rates = torch.sin(40 * times[..., None] + phase) * torch.tensor([0.4, 0.8, 0.3])
    return times, rates


def test_homographies_and_pose_counts_match_geometry():
    times, rates = gyro_batch()
    start, end = times[:, 0], times[:, -1]
    counts = recipe.pose_counts(times, rates, K, start, end, SHAPE, spacing=0.5)
    counts[1] = 9  # a padded item
    h, w = recipe.homographies(times, rates, K, start, end, counts)
    for b in range(len(times)):
        args = (times[b], rates[b], K, float(start[b]), float(end[b]))
        assert recipe.pose_counts(
            times[b : b + 1], rates[b : b + 1], K, start[b : b + 1], end[b : b + 1], SHAPE,
            spacing=0.5,
        ).item() == pose_count(*args, SHAPE, spacing=0.5)  # fmt: skip
        n = int(counts[b])
        ref_h, ref_w = exposure_homographies(*args, samples=n)
        # 016 §7.2's 1e-6 px: torch.linspace (the reference's query times) errs by ~1e-9 s
        torch.testing.assert_close(h[b, :n], ref_h, rtol=0, atol=1e-6)
        torch.testing.assert_close(w[b, :n], ref_w, rtol=0, atol=1e-12)
        assert (w[b, n:] == 0).all()


@pytest.mark.parametrize("case", ["identity", "translation", "rotation", "borders", "behind"])
def test_render_equals_motion_blur(case):
    q = 5
    h = torch.eye(3, dtype=torch.float64).repeat(q, 1, 1)
    if case == "translation":
        h[:, 0, 2] = torch.linspace(-2.5, 3.0, q)
        h[:, 1, 2] = torch.linspace(1.0, -0.75, q)
    if case == "rotation":
        times, rates = gyro_batch(1)
        h = exposure_homographies(times[0], rates[0] * 5, K, 0.0, float(times[0, -1]), samples=q)[0]
    if case == "borders":  # whole-pixel shifts land exactly on the last row and column
        h[:, 0, 2] = torch.arange(q) - 2.0
        h[:, 1, 2] = 2.0 - torch.arange(q)
    if case == "behind":
        h[-1, 2] = torch.tensor([0.0, 0.0, -1.0])
    weights = torch.rand(q, dtype=torch.float64) + 0.1
    weights = weights / weights.sum()
    if case == "behind":
        weights[-1] = 0
        weights = weights / weights.sum()
    image = torch.rand(3, *SHAPE, dtype=torch.float64)
    op = MotionBlur(h, weights, SHAPE)
    blurred, mask = recipe.render(image[None], h[None], weights[None])
    assert blurred.isfinite().all()
    assert torch.equal(mask[0], op.mask)
    torch.testing.assert_close(blurred[0] * op.mask, op.forward(image), rtol=0, atol=1e-5)


def test_crop_operator_restricts_full_operator():
    """E3: the crop operator equals the full operator on the crop's valid pixels."""
    times, rates = gyro_batch(1)
    start, end = times[:, 0], times[:, -1]
    count = torch.tensor([7])
    full_h, w = recipe.homographies(times, rates, K, start, end, count)
    image = torch.rand(3, *SHAPE, dtype=torch.float64)
    offset = torch.tensor([[17, 9]])
    crop_k = recipe.crop_intrinsics(K, offset)
    crop_h, _ = recipe.homographies(times, rates, crop_k, start, end, count)
    patch = image[None, :, 9:41, 17:57]
    blurred, mask = recipe.render(patch, crop_h, w)
    reference = MotionBlur(full_h[0], w[0], SHAPE, mask=torch.ones(SHAPE, dtype=torch.bool))
    expected = reference.forward(image)[:, 9:41, 17:57]
    assert 0.2 < mask.float().mean() < 1
    torch.testing.assert_close(blurred[0] * mask[0], expected * mask[0], rtol=0, atol=1e-9)


def test_untrained_recipe_is_the_analytic_h_and_gradients_are_finite():
    net = recipe.RecipeNet().double()
    assert 0.9e6 < sum(p.numel() for p in net.parameters()) < 1.3e6
    times, rates = gyro_batch(2)
    start, end = times[:, 0], times[:, -1]
    t, absolute = recipe.grid_times(start, end)
    imu = torch.cat((recipe.interp(times, rates, absolute).transpose(1, 2),
                     torch.zeros(2, 3, recipe.GRID, dtype=torch.float64)), 1)  # fmt: skip
    present = torch.tensor([[True] * 3 + [False] * 3] * 2)
    delta = net(imu, present, t, torch.rand(2, 5, dtype=torch.float64))
    assert delta.shape == (2, 3, recipe.GRID) and (delta == 0).all()
    corrected = rates + recipe.interp(absolute, delta.transpose(1, 2), times)
    count = torch.tensor([9, 11])
    h, _ = recipe.homographies(times, corrected, K, start, end, count)
    ref, _ = recipe.homographies(times, rates, K, start, end, count)
    assert torch.equal(h, ref)
    net.head.weight.data.normal_(0, 0.1)
    delta = net(imu, present, t, torch.rand(2, 5, dtype=torch.float64))
    assert delta.abs().max() < recipe.DELTA_MAX
    corrected = rates + recipe.interp(absolute, delta.transpose(1, 2), times)
    h, w = recipe.homographies(times, corrected, K, start, end, count)
    blurred, _ = recipe.render(torch.rand(2, 3, *SHAPE, dtype=torch.float64), h, w)
    blurred.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in net.parameters() if p.grad is not None)
    assert net.head.weight.grad.abs().sum() > 0


def test_corruption_is_identity_at_zero_strength_and_bounded_at_full():
    times, rates = gyro_batch(4, 19)
    draw = recipe.draw_corruption(4, 19, 0.0, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(recipe.corrupt(times, rates, draw), rates)
    draw = recipe.draw_corruption(4, 19, kinds=("bias",), generator=torch.Generator())
    diff = recipe.corrupt(times, rates, draw) - rates
    assert diff.std(1).max() < 1e-12 and diff.abs().max() <= 0.05
    draw = recipe.draw_corruption(64, 19)
    assert draw["offset"].abs().max() <= 0.005 and draw["scale"].abs().max() <= 0.03


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    reason="needs MPS with the CPU fallback unset",
)
def test_mps_training_fails_loudly_instead_of_falling_back():
    """016 §7.1: grid_sample's backward has no MPS kernel in torch 2.10; it must error."""
    h = torch.eye(3).repeat(1, 3, 1, 1).to("mps").requires_grad_()
    w = torch.full((1, 3), 1 / 3, device="mps")
    blurred, _ = recipe.render(torch.rand(1, 3, 8, 8, device="mps"), h, w)
    with pytest.raises(NotImplementedError):
        blurred.sum().backward()
