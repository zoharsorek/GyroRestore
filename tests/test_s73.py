"""019 §73 B2 mechanics: noise-level function recovery and the noise_map reductions."""

import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import noise_level_function, noise_map, restore_pnp


def _ramp_image(seed, a=4e-4, b=1e-5):
    g = torch.Generator().manual_seed(seed)
    clean = torch.linspace(0.05, 0.9, 256)[None, None, :].expand(3, 256, 256).clone()
    sigma = (a * clean + b).sqrt()
    return clean + torch.randn(clean.shape, generator=g) * sigma


def test_nlf_recovers_a_known_poisson_gaussian_curve():
    y = _ramp_image(0)
    for hp in ("box5", "laplacian"):
        a, b = noise_level_function(y, torch.ones(256, 256, dtype=torch.bool), highpass=hp)
        for mu in (0.2, 0.5, 0.8):
            est, true = (a * mu + b) ** 0.5, (4e-4 * mu + 1e-5) ** 0.5
            assert abs(est - true).max() / true < 0.1, (hp, mu, est, true)


def _blur():
    poses = torch.eye(3).repeat(3, 1, 1)
    poses[1, 0, 2], poses[2, 0, 2] = 2.0, 4.0
    return MotionBlur(poses, torch.full((3,), 1 / 3), (32, 32))


def test_constant_noise_map_equals_homoscedastic_path():
    op, y = _blur(), torch.rand(3, 32, 32)
    den = lambda z, s: z.clamp(0, 1)  # noqa: E731
    kw = dict(noise_sigma=0.01, stages=3, cg_steps=200, rtol=1e-10)
    plain = restore_pnp(y, op.forward, op.adjoint, den, **kw).image
    flat = restore_pnp(y, op.forward, op.adjoint, den, noise_map=torch.full_like(y, 0.01), **kw)
    assert torch.allclose(plain, flat.image, atol=1e-6)
    # with IRLS: a constant map gives c = m·σ, the same as robust_sigmas on the scalar path
    a = restore_pnp(y, op.forward, op.adjoint, den, robust_sigmas=3, **kw).image
    b = restore_pnp(y, op.forward, op.adjoint, den, robust_sigmas=3,
                    noise_map=torch.full_like(y, 0.01), **kw).image  # fmt: skip
    assert torch.allclose(a, b, atol=1e-6)


def test_noise_map_floor_and_shape():
    m = noise_map(torch.zeros(3, 8, 8), [0.0] * 3, [0.0] * 3)
    assert m.shape == (3, 8, 8) and abs(float(m.min()) - 1e-3) < 1e-9
