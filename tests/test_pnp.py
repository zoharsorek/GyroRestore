import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import dense_blur

from gyrorestore.pnp import blind_sigma, restore_pnp, schedule


def test_original_schedule_reference():
    reference = json.loads((Path(__file__).parent / "fixtures/dpir-reference.json").read_text())
    rhos, sigmas = schedule(0.03)
    np.testing.assert_allclose(rhos, reference["rhos"], rtol=1e-6)
    np.testing.assert_allclose(sigmas, reference["sigmas"], rtol=1e-6)
    low_rho, low_sigma = schedule(1e-4)
    assert low_sigma[-1] == np.float32(1e-4)
    assert low_rho[-1] == pytest.approx(23.0)


def test_periodic_update_matches_independent_fft_solution():
    y = torch.rand(1, 8, 9, dtype=torch.float64)
    kernel = torch.zeros(8, 9, dtype=y.dtype)

    def forward(x):
        return 0.2 * x + 0.5 * x.roll(1, -1) + 0.3 * x.roll(2, -1)

    def adjoint(x):
        return 0.2 * x + 0.5 * x.roll(-1, -1) + 0.3 * x.roll(-2, -1)

    # Exact decimal coefficients on both independent paths.
    kernel[0, :3] = torch.tensor([0.2, 0.5, 0.3], dtype=y.dtype)
    spectrum = torch.fft.fft2(kernel)
    rhos, _ = schedule(0.03, 3)
    expected = y.clone()
    for rho in rhos:
        expected = (
            torch.fft.ifft2(
                (spectrum.conj() * torch.fft.fft2(y) + float(rho) * torch.fft.fft2(expected))
                / (spectrum.abs().square() + float(rho))
            ).real
            * 0.9
        )
    result = restore_pnp(
        y, forward, adjoint, lambda x, s: x * 0.9, noise_sigma=0.03, stages=3, rtol=1e-12
    )
    assert all(s.converged for s in result.solves)
    torch.testing.assert_close(result.image, expected, atol=1e-9, rtol=1e-9)


def test_spatial_mask_and_stage_order_against_dense_reference(motion_case):
    op = motion_case
    y = torch.rand(1, *op.shape, dtype=torch.float64)
    mask = op.mask[None].clone()
    mask[:, 2, 2] = False
    h = dense_blur(op.homographies, op.weights, op.shape, op.mask)
    h = h[mask.flatten()]
    observed = y.flatten()[mask.flatten()]
    expected = y.flatten()
    rhos, _ = schedule(0.03, 2)
    for rho in rhos:
        expected = (
            torch.linalg.solve(
                h.T @ h + float(rho) * torch.eye(y.numel(), dtype=y.dtype),
                h.T @ observed + float(rho) * expected,
            )
            - 0.1
        )
    result = restore_pnp(
        y,
        op.forward,
        op.adjoint,
        lambda x, s: x - 0.1,
        noise_sigma=0.03,
        stages=2,
        mask=mask,
        rtol=1e-12,
        cg_steps=200,
    )
    assert len(result.solves) == 2 and all(s.converged for s in result.solves)
    torch.testing.assert_close(result.image.flatten(), expected, atol=1e-8, rtol=1e-8)
    assert not result.image.requires_grad
    limited = restore_pnp(
        y,
        op.forward,
        op.adjoint,
        lambda x, s: x,
        noise_sigma=0.03,
        stages=1,
        cg_steps=1,
        rtol=1e-12,
    )
    assert not limited.solves[0].converged


@pytest.mark.parametrize(
    "sigma,stages,start",
    [(0, 8, 0.2), (-1, 8, 0.2), (0.03, 0, 0.2), (float("nan"), 8, 0.2), (0.03, 8, 0)],
)
def test_invalid_schedule(sigma, stages, start):
    with pytest.raises(ValueError):
        schedule(sigma, stages, start)


@pytest.mark.parametrize(
    "image",
    [torch.ones(4, 4), torch.ones(1, 4, 4, dtype=torch.long), torch.full((1, 4, 4), float("nan"))],
)
def test_invalid_observation(image):
    with pytest.raises(ValueError):
        restore_pnp(image, lambda x: x, lambda x: x, lambda x, s: x, noise_sigma=0.03)


@pytest.mark.parametrize(
    "mask",
    [
        torch.ones(1, 4, 4),
        torch.ones(4, 4, dtype=torch.bool),
        torch.zeros(1, 4, 4, dtype=torch.bool),
    ],
)
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        restore_pnp(
            torch.ones(1, 4, 4),
            lambda x: x,
            lambda x: x,
            lambda x, s: x,
            noise_sigma=0.03,
            mask=mask,
        )


@pytest.mark.parametrize(
    "output",
    [
        torch.ones(4, 4),
        torch.ones(1, 4, 4, dtype=torch.float64),
        torch.full((1, 4, 4), float("nan")),
    ],
)
def test_invalid_denoiser_output(output):
    with pytest.raises(ValueError, match="denoiser"):
        restore_pnp(
            torch.ones(1, 4, 4), lambda x: x, lambda x: x, lambda x, s: output, noise_sigma=0.03
        )


def test_blind_sigma_matches_skimage_and_ignores_outside_support():
    from skimage.restoration import estimate_sigma

    rng = np.random.default_rng(0)
    image = rng.normal(0.5, 0.02, (37, 52, 3))
    full = np.ones(image.shape[:2], bool)
    reference = estimate_sigma(image, channel_axis=-1, average_sigmas=True)
    assert blind_sigma(image, full) == pytest.approx(reference, abs=1e-12)
    corrupted, support = image.copy(), full.copy()
    corrupted[:, 30:] += rng.normal(0, 1, corrupted[:, 30:].shape)
    support[:, 30:] = False
    left = blind_sigma(image[:, :30], np.ones((37, 30), bool))
    assert blind_sigma(corrupted, support) == pytest.approx(left, rel=0.2)
    assert blind_sigma(corrupted, full) > 2 * left  # median is robust, but not to 42 %
    with pytest.raises(ValueError):
        blind_sigma(image, np.zeros_like(full))
    with pytest.raises(ValueError):
        blind_sigma(image[..., 0], full)


def test_initial_iterate_and_start_sigma_reach_the_solver():
    y = torch.rand(1, 6, 7, dtype=torch.float64)
    identity = lambda x: x  # noqa: E731
    seen = []

    def denoiser(x, sigma):
        seen.append(sigma)
        return x

    start = torch.full_like(y, 0.25)
    out = restore_pnp(y, identity, identity, denoiser, noise_sigma=0.01, stages=2,
                      initial=start, start_sigma=0.05)  # fmt: skip
    assert seen[0] == pytest.approx(0.05, rel=1e-6) and seen[-1] == pytest.approx(0.01, rel=1e-6)
    # identity H: each solve is (y + rho x) / (1 + rho), so the start must pull below y
    assert not torch.allclose(out.image, y)
    with pytest.raises(ValueError):
        restore_pnp(y, identity, identity, denoiser, noise_sigma=0.01, initial=start[:, :3])


def test_robust_scale_reweights_from_second_stage_against_dense_reference(motion_case):
    op = motion_case
    y = torch.rand(2, *op.shape, dtype=torch.float64)
    mask = op.mask[None].expand(2, -1, -1)
    h = dense_blur(op.homographies, op.weights, op.shape, op.mask)
    c, rhos = 0.1, schedule(0.03, 2)[0]
    expected = y.clone()
    for stage, rho in enumerate(rhos):
        squared = (op.forward(expected) - y).square().mean(0)
        weight = op.mask / (1 + squared / c**2) if stage else op.mask.to(y.dtype)
        hw = h * weight.flatten()[:, None]
        expected = torch.stack([
            torch.linalg.solve(h.T @ hw + float(rho) * torch.eye(h.shape[1], dtype=y.dtype),
                               hw.T @ y[k].flatten() + float(rho) * expected[k].flatten())
            for k in range(2)
        ]).reshape_as(y) - 0.1  # fmt: skip
    result = restore_pnp(y, op.forward, op.adjoint, lambda x, s: x - 0.1, noise_sigma=0.03,
                         stages=2, mask=mask, rtol=1e-12, cg_steps=200, robust_scale=c)  # fmt: skip
    torch.testing.assert_close(result.image, expected, atol=1e-8, rtol=1e-8)


def _ops(seed):
    torch.manual_seed(seed)
    k = torch.rand(3, dtype=torch.float64)
    k = k / k.sum()

    def forward(x):
        return k[0] * x + k[1] * x.roll(1, -1) + k[2] * x.roll(2, -2)

    def adjoint(x):
        return k[0] * x + k[1] * x.roll(-1, -1) + k[2] * x.roll(-2, -2)

    return forward, adjoint


def test_ensemble_of_one_reproduces_single_operator():
    from gyrorestore.pnp import ensemble_operator

    y = torch.rand(3, 8, 9, dtype=torch.float64)
    f, a = _ops(0)
    fe, ae = ensemble_operator([f], [a])

    def den(x, s):
        return x * 0.9

    single = restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3).image
    ens = restore_pnp(y, fe, ae, den, noise_sigma=0.03, stages=3).image
    torch.testing.assert_close(ens, single)


def test_ensemble_normal_operator_symmetric_psd_and_adjoint():
    from gyrorestore.pnp import ensemble_operator

    ops = [_ops(s) for s in range(4)]
    fe, ae = ensemble_operator([o[0] for o in ops], [o[1] for o in ops])
    x, z = torch.rand(2, 3, 8, 9, dtype=torch.float64)
    r = torch.rand(4, 3, 8, 9, dtype=torch.float64)
    assert float((fe(x) * r).sum()) / 4 == pytest.approx(float((x * ae(r)).sum()))
    normal = lambda v: ae(fe(v))  # noqa: E731
    assert float((normal(x) * z).sum()) == pytest.approx(float((x * normal(z)).sum()))
    assert float((normal(x) * x).sum()) >= 0
    y = torch.rand(3, 8, 9, dtype=torch.float64)
    expected = sum(o[1](y) for o in ops) / 4
    torch.testing.assert_close(ae(y), expected)


def test_saturated_one_sided_and_frozen_robust_weights():
    y = torch.rand(3, 8, 9, dtype=torch.float64) * 0.5
    y[:, 2:4, 3:5] = 1.0
    sat = y >= 0.98
    f, a = _ops(1)

    def den(x, s):
        return x

    plain = restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3, mask=~sat).image
    none_sat = torch.zeros_like(sat)
    same = restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3, mask=~sat, saturated=none_sat)
    torch.testing.assert_close(same.image, plain)
    pulled = restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3, mask=~sat, saturated=sat).image
    assert float(f(pulled)[sat].mean()) > float(f(plain)[sat].mean())
    with pytest.raises(ValueError):
        restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3, saturated=sat)
    frozen0 = restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3, robust_scale=1e6,
                          robust_freeze=1).image  # fmt: skip
    torch.testing.assert_close(frozen0, restore_pnp(y, f, a, den, noise_sigma=0.03, stages=3).image,
                               rtol=1e-6, atol=1e-8)  # fmt: skip


def test_s2b_with_huge_c_equals_s2a_and_weighted_normal_is_spd():
    y = torch.rand(3, 8, 9, dtype=torch.float64) * 0.5
    y[:, 2:4, 3:5] = 1.0
    sat = y >= 0.98
    f, a = _ops(2)

    def den(x, s):
        return x

    kw = {"noise_sigma": 0.03, "stages": 4, "mask": ~sat, "saturated": sat}
    s2a = restore_pnp(y, f, a, den, **kw).image
    res = restore_pnp(y, f, a, den, robust_sigmas=1e9, robust_freeze=2, **kw)
    torch.testing.assert_close(res.image, s2a, rtol=1e-6, atol=1e-8)
    assert res.robust.shape == (1, 8, 9) and float(res.robust.min()) > 0.999
    assert restore_pnp(y, f, a, den, **kw).robust is None
    w = torch.rand(1, 8, 9, dtype=torch.float64)
    x, z = torch.rand(2, 3, 8, 9, dtype=torch.float64)
    normal = lambda v: a(f(v) * w)  # noqa: E731
    assert float((normal(x) * z).sum()) == pytest.approx(float((x * normal(z)).sum()))
    assert float((normal(x) * x).sum()) >= 0


def test_t5_data_weight_ones_is_identity_and_weights_the_solve():
    y = torch.rand(3, 8, 9, dtype=torch.float64) * 0.5
    f, a = _ops(2)

    def den(x, s):
        return x

    kw = {"noise_sigma": 0.03, "stages": 3}
    base = restore_pnp(y, f, a, den, **kw).image
    ones = restore_pnp(y, f, a, den, data_weight=torch.ones(1, 8, 9, dtype=torch.float64), **kw)
    torch.testing.assert_close(ones.image, base)
    w = torch.full((1, 8, 9), 0.5, dtype=torch.float64)
    w[:, :4] = 1.0
    assert not torch.allclose(restore_pnp(y, f, a, den, data_weight=w, **kw).image, base)
    with pytest.raises(ValueError):
        restore_pnp(y, f, a, den, data_weight=w, robust_sigmas=3.0, **kw)
    with pytest.raises(ValueError):
        restore_pnp(y, f, a, den, data_weight=w * 0, **kw)
