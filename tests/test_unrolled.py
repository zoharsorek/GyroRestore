import pytest
import torch

from gyrorestore.drunet import DRUNet
from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import schedule
from gyrorestore.unrolled import DISPLACEMENT_SCALE, Unrolled, displacement_field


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
    out, converged = model(y, 0.02, op=op, mask=op.mask.expand(3, -1, -1))
    assert out.shape == y.shape and out.isfinite().all() and len(converged) == 8
    out.square().mean().backward()
    assert model.prior.m_head.weight.grad.abs().sum() > 0
    assert model.mlp[-1].bias.grad.abs().sum() > 0  # data-step parameters receive gradient


def test_b4_starts_as_the_prior_and_matches_m0_size():
    extra_channels = 19
    m0 = Unrolled(tiny_prior()).double()
    b4 = Unrolled(tiny_prior(), extra_channels=extra_channels).double()
    added = sum(p.numel() for p in b4.parameters()) - sum(p.numel() for p in m0.parameters())
    assert added == (3 + extra_channels) * b4.prior.m_head.out_channels * 9  # y + extra
    y = torch.rand(3, 16, 16, dtype=torch.float64)
    zeros = torch.zeros(extra_channels, 16, 16, dtype=torch.float64)
    random = torch.rand_like(zeros)
    out, converged = b4(y, 0.02, extra=random)
    torch.testing.assert_close(out, b4(y, 0.02, extra=zeros)[0])
    assert converged == []
    out.mean().backward()
    assert b4.prior.m_head.weight.grad[:, 4:].abs().sum() > 0  # new channels can learn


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
        model(y[:, :12], 0.02, op=op, mask=op.mask)
    with pytest.raises(ValueError):
        model(y, 0.02, op=op)
    with pytest.raises(ValueError):
        model(y, 0.02, extra=torch.zeros(1, 16, 16, dtype=torch.float64))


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
    model = Unrolled(tiny_prior(), cg_steps=300).double()
    with torch.no_grad():
        out, converged = model(y, 0.02, op=op, mask=mask)

        def prior(x, sigma):
            return model.prior(torch.cat([x, torch.full_like(x[:1], sigma)])[None])[0]

        reference = restore_pnp(y, op.forward, op.adjoint, prior, noise_sigma=0.02, mask=mask,
                                initial=y)  # fmt: skip
    assert all(converged)
    torch.testing.assert_close(out, reference.image, rtol=1e-6, atol=1e-6)


def test_displacement_field_and_prior_is_not_mutated():
    poses = torch.eye(3, dtype=torch.float64).repeat(9, 1, 1)
    poses[:, 0, 2] = torch.linspace(-2, 2, 9, dtype=torch.float64)
    field = displacement_field(poses, (6, 8))
    assert field.shape == (18, 6, 8)
    expected = torch.tensor(-2 / DISPLACEMENT_SCALE, dtype=field.dtype)
    torch.testing.assert_close(field[0, 3, 4], expected)
    assert field[0, 3, 0] == 0  # mapped point leaves the image
    assert (field[1::2] == 0).all()  # no vertical motion
    prior = tiny_prior()
    Unrolled(prior, extra_channels=19)
    assert prior.m_head.in_channels == 4
    with pytest.raises(ValueError):
        displacement_field(poses[0], (6, 8))
