import pytest
import torch

from gyrorestore.drunet import DRUNet
from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import schedule
from gyrorestore.unrolled import Unrolled


def tiny_prior():
    torch.manual_seed(0)
    return DRUNet(3, widths=(4, 8, 8, 8), blocks=2).double()


def shift_operator(shape):
    poses = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([-1.0, 0.0, 1.0])
    return MotionBlur(poses, torch.full((3,), 1 / 3, dtype=torch.float64), shape)


def test_untrained_schedule_is_dpir():
    model = Unrolled(tiny_prior()).double()
    rho, sigma = model.schedule(0.02)
    reference_rho, reference_sigma = schedule(0.02)
    torch.testing.assert_close(sigma, torch.tensor(reference_sigma, dtype=sigma.dtype), rtol=1e-6,
                               atol=0)  # fmt: skip
    torch.testing.assert_close(rho, torch.tensor(reference_rho, dtype=rho.dtype), rtol=1e-5, atol=0)


def test_m0_trains_end_to_end_through_the_operator():
    y = torch.rand(3, 16, 16, dtype=torch.float64)
    op = shift_operator((16, 16))
    model = Unrolled(tiny_prior()).double()
    out, converged = model(y, 0.02, op, op.mask.expand(3, -1, -1))
    assert out.shape == y.shape and out.isfinite().all() and len(converged) == 8
    out.square().mean().backward()
    assert model.prior.m_head.weight.grad.abs().sum() > 0
    assert model.mlp[-1].bias.grad.abs().sum() > 0  # data-step parameters receive gradient


def test_invalid_inputs():
    model = Unrolled(tiny_prior()).double()
    y = torch.rand(3, 16, 16, dtype=torch.float64)
    op = shift_operator((16, 16))
    with pytest.raises(ValueError):
        Unrolled(tiny_prior(), iterations=1)
    with pytest.raises(ValueError):
        Unrolled(tiny_prior(), cg_steps=0)
    with pytest.raises(ValueError):
        model.schedule(0.0)
    with pytest.raises(ValueError):
        model(y[:, :12], 0.02, op, op.mask)


def test_crop_operator_is_the_full_operator_restricted_to_the_crop():
    """002 Amendment 2 part 4 rule: shift the principal point; the crop recomputes its mask."""
    k = torch.tensor([[40.0, 0, 20], [0, 40.0, 16], [0, 0, 1]], dtype=torch.float64)
    times = torch.linspace(0, 0.01, 5, dtype=torch.float64)
    gyro = torch.tensor([[0.3, -0.5, 0.2]], dtype=torch.float64).repeat(5, 1)
    full = MotionBlur(*exposure_homographies(times, gyro, k, 0.0, 0.01, samples=7), (32, 40))
    top, left, size = 8, 8, (16, 24)
    shifted = k.clone()
    shifted[0, 2] -= left
    shifted[1, 2] -= top
    crop = MotionBlur(*exposure_homographies(times, gyro, shifted, 0.0, 0.01, samples=7), size)
    image = torch.rand(1, 32, 40, dtype=torch.float64)
    window = (slice(None), slice(top, top + size[0]), slice(left, left + size[1]))
    inside = crop.forward(image[window])
    reference = full.forward(image)[window]
    assert crop.mask.any() and (crop.mask <= full.mask[window[1:]]).all()
    torch.testing.assert_close(inside[:, crop.mask], reference[:, crop.mask])


def test_m0_with_exact_solves_equals_pnp_at_init():
    """Untrained M0 with enough CG steps is DPIR's HQS with the same (shared) denoiser."""
    from gyrorestore.pnp import restore_pnp

    y = torch.rand(3, 16, 16, dtype=torch.float64)
    op = shift_operator((16, 16))
    mask = op.mask.expand(3, -1, -1)
    model = Unrolled(tiny_prior(), cg_steps=300, rtol=1e-12).double()
    with torch.no_grad():
        out, converged = model(y, 0.02, op, mask)

        def prior(x, sigma):
            return model.prior(torch.cat([x, torch.full_like(x[:1], sigma)])[None])[0]

        reference = restore_pnp(y, op.forward, op.adjoint, prior, noise_sigma=0.02, mask=mask,
                                initial=y, rtol=1e-12)  # fmt: skip
    assert all(converged)
    torch.testing.assert_close(out, reference.image, rtol=1e-6, atol=1e-6)


def test_018_floor_base_is_dpir_floor3_at_init():
    floor = 7.65 / 255
    model = Unrolled(tiny_prior(), features=3, floor=floor, bound=2.0).double()
    rho, sigma = model.schedule(0.002, context=[-6.0, -9.0, -12.0])
    reference_rho, reference_sigma = schedule(floor)
    torch.testing.assert_close(sigma, torch.tensor(reference_sigma, dtype=sigma.dtype), rtol=1e-6,
                               atol=0)  # fmt: skip
    torch.testing.assert_close(rho, torch.tensor(reference_rho, dtype=rho.dtype), rtol=1e-5, atol=0)


def test_018_guard_bounds_factors_and_clips_context():
    floor = 7.65 / 255
    model = Unrolled(tiny_prior(), features=3, floor=floor, bound=2.0).double()
    with torch.no_grad():
        model.mlp[-1].bias.fill_(50.0)  # an extreme learned correction
        model.mlp[-1].weight.normal_()
    untrained = Unrolled(tiny_prior(), features=3, floor=floor, bound=2.0).double()
    _, base_sigma = untrained.schedule(0.002, context=[-6.0, -9.0, -12.0])  # double, not float32
    _, sigma = model.schedule(0.002, context=[-6.0, -9.0, -12.0])
    ratio = sigma / base_sigma
    assert (ratio <= 2 + 1e-9).all() and (ratio >= 0.5 - 1e-9).all()
    model.lo.copy_(torch.tensor([-5.0, -5.0, -5.0]))
    model.hi.copy_(torch.tensor([-1.0, -1.0, -1.0]))
    far, _ = model.schedule(0.002, context=[-60.0, 9.0, -1.0])
    edge, _ = model.schedule(0.002, context=[-5.0, -1.0, -1.0])
    torch.testing.assert_close(far, edge)
    with pytest.raises(ValueError):
        Unrolled(tiny_prior(), bound=1.0)


def test_gamma_prior_matches_gamma_denoise_and_passes_sigma_gradient():
    from gyrorestore.drunet import gamma_denoise
    from gyrorestore.unrolled import gamma_prior

    prior = tiny_prior()
    z = torch.rand(3, 16, 16, dtype=torch.float64) * 1.2 - 0.1
    sigma = torch.tensor(0.03, dtype=torch.float64, requires_grad=True)
    out = gamma_prior(prior, z, sigma)
    torch.testing.assert_close(out, gamma_denoise(prior, z, 0.03, sigma_map=False))
    out.sum().backward()
    assert sigma.grad.abs() > 0


def test_early_stop_only_changes_the_solve_budget():
    y = torch.rand(3, 16, 16, dtype=torch.float64)
    op = shift_operator((16, 16))
    model = Unrolled(tiny_prior(), cg_steps=200, rtol=1e-10, gamma=True).double()
    with torch.no_grad():
        full, _ = model(y, 0.02, op, op.mask.expand(3, -1, -1).double())
        model.early_stop = True
        early, converged = model(y, 0.02, op, op.mask.expand(3, -1, -1).double())
    assert all(converged)
    torch.testing.assert_close(early, full, rtol=1e-6, atol=1e-8)


def test_robust_head_init_floor_and_gradient():
    from gyrorestore.unrolled import W_FLOOR, RobustHead

    torch.manual_seed(0)
    op = shift_operator((16, 16))
    y = op.forward(torch.rand(3, 16, 16, dtype=torch.float64))
    mask = op.mask.expand(3, -1, -1).double()
    robust = Unrolled(tiny_prior(), cg_steps=20, gamma=True, robust_head=RobustHead()).double()
    with torch.no_grad():
        robust(y, 0.1, op, mask)
    assert robust.stats["sigma_factor"] == 1.0 and abs(robust.stats["k"] - 30) < 1e-6
    assert robust.stats["w_mean"] > 0.9  # neutrality on real data: the §77r smoke's w_mean
    with torch.no_grad():
        robust.robust_head.out.bias.fill_(-50)  # k → 1, a → −log 4: c far below the residuals
        robust(y, 0.1, op, mask)
    assert robust.stats["w_mean"] >= W_FLOOR - 1e-12
    with torch.no_grad():
        robust.robust_head.out.bias.zero_()
    out, _ = robust(y, 0.1, op, mask)
    out.sum().backward()
    assert robust.robust_head.out.weight.grad.abs().sum() > 0
