import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from gyrorestore.pnp import schedule
from gyrorestore.poisson_tv import poisson_tv_energy, poisson_tv_prox, restore_poisson_tv


def test_identity_poisson_quadratic_closed_form_with_background_and_mask():
    y = torch.linspace(0.05, 0.9, 12, dtype=torch.float64).reshape(1, 3, 4)
    prior = torch.full_like(y, 0.4)
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[..., 0] = False
    beta, scale, background, eps = 2.0, 0.3, 0.07, 1e-8
    result = poisson_tv_prox(
        y,
        lambda z: z,
        prior,
        beta=beta,
        shot_scale=scale,
        lambda_tv=0,
        mask=mask,
        background=background,
        eps_counts=eps,
        lr=0.02,
        max_steps=2000,
        kkt_tolerance=1e-6,
    )
    b = 1 / scale - beta * (prior + background + eps)
    root = (-b + torch.sqrt(b.square() + 4 * beta * y / scale)) / (2 * beta)
    expected = torch.where(mask, (root - background - eps).clamp_min(0), prior)
    assert result.converged and result.projected_kkt <= 1e-6
    torch.testing.assert_close(result.image, expected, atol=2e-6, rtol=2e-6)
    assert result.objective < result.history[0] and not result.image.requires_grad
    zero = poisson_tv_prox(
        torch.zeros_like(y), lambda z: z, torch.zeros_like(y), beta=1, shot_scale=1, lambda_tv=0
    )
    assert zero.converged and zero.iterations == 0 and zero.image.count_nonzero() == 0


def test_nonzero_tv_matches_independent_numpy_optimization_and_gradient():
    a = np.eye(4) * 0.8 + np.roll(np.eye(4), 1, axis=1) * 0.2
    y = np.array([0.15, 0.85, 0.25, 0.65])

    def reference(z):
        image = z.reshape(2, 2)
        dx, dy = np.zeros((2, 2)), np.zeros((2, 2))
        dx[:, 0] = image[:, 1] - image[:, 0]
        dy[0, :] = image[1, :] - image[0, :]
        mu = a @ z
        tv = np.sum(np.sqrt(dx**2 + dy**2 + 0.02**2) - 0.02)
        return (
            np.sum(mu - y * np.log(mu + 1e-8)) / 0.1 + 0.2 * tv + 1.5 * np.sum((z - 0.5) ** 2)
        ) / 4

    best = minimize(
        reference,
        np.full(4, 0.5),
        method="L-BFGS-B",
        bounds=[(0, None)] * 4,
        options=dict(ftol=1e-14, gtol=1e-9),
    )
    assert best.success
    tensor_y = torch.tensor(y).reshape(1, 2, 2)
    prior = torch.full_like(tensor_y, 0.5)
    matrix = torch.tensor(a)

    def forward(z):
        return (matrix @ z.flatten()).reshape_as(z)

    result = poisson_tv_prox(
        tensor_y,
        forward,
        prior,
        beta=3,
        shot_scale=0.1,
        lambda_tv=0.2,
        eps_tv=0.02,
        eps_counts=1e-8,
        max_steps=2000,
        lr=0.01,
        kkt_tolerance=1e-6,
    )
    assert result.converged
    np.testing.assert_allclose(result.image.numpy().flatten(), best.x, atol=2e-6, rtol=2e-6)
    assert abs(result.objective - best.fun) < 1e-10
    x = prior.clone().requires_grad_()
    value = poisson_tv_energy(
        x,
        tensor_y,
        forward,
        prior,
        torch.ones_like(x, dtype=torch.bool),
        0,
        3,
        0.1,
        0.2,
        1e-8,
        0.02,
    )
    gradient = torch.autograd.grad(value, x)[0].numpy().flatten()
    finite = [
        (
            reference(np.full(4, 0.5) + np.eye(4)[i] * 1e-6)
            - reference(np.full(4, 0.5) - np.eye(4)[i] * 1e-6)
        )
        / 2e-6
        for i in range(4)
    ]
    np.testing.assert_allclose(gradient, finite, atol=1e-8, rtol=1e-8)


def test_outer_stages_keep_schedule_coupling_and_cap_visibility():
    y = torch.full((1, 2, 2), 0.5, dtype=torch.float64)
    seen = []

    def denoiser(x, level):
        seen.append((x.clone(), level))
        return x * 0.9

    result = restore_poisson_tv(
        y,
        lambda z: z,
        denoiser,
        noise_sigma=0.03,
        lambda_tv=0.1,
        stages=2,
        max_steps=1,
        kkt_tolerance=1e-12,
    )
    assert len(result.solves) == len(seen) == 2
    assert result.noise_levels == tuple(float(v) for v in schedule(0.03, 2)[1])
    assert result.shot_scale == 0.03**2 / 0.5
    assert not result.solves[1].converged
    torch.testing.assert_close(result.image, seen[-1][0] * 0.9)
    explicit = restore_poisson_tv(
        y, lambda z: z, lambda x, _: x, noise_sigma=0.03, lambda_tv=0, shot_scale=1, max_steps=1
    )
    assert len(explicit.solves) == 8 and explicit.shot_scale == 1


def test_invalid_inputs_and_nonfinite_paths_are_not_hidden():
    y = torch.full((1, 2, 2), 0.5, dtype=torch.float64)
    base = dict(beta=1, shot_scale=1, lambda_tv=0)
    for extra in (
        dict(beta=0),
        dict(lambda_tv=-1),
        dict(max_steps=0),
        dict(lr=float("nan")),
        dict(background=-1),
        dict(mask=torch.zeros_like(y, dtype=torch.bool)),
        dict(mask=torch.ones_like(y)),
    ):
        with pytest.raises(ValueError):
            poisson_tv_prox(y, lambda z: z, y, **(base | extra))
    with pytest.raises(ValueError):
        poisson_tv_prox(-y, lambda z: z, y, **base)
    with pytest.raises(ValueError):
        poisson_tv_prox(y, lambda z: -z, y, **base)
    with pytest.raises(ValueError):
        restore_poisson_tv(
            y,
            lambda z: z,
            lambda x, _: x,
            noise_sigma=0.03,
            lambda_tv=0,
            mask=torch.zeros_like(y, dtype=torch.bool),
        )
    with pytest.raises(ValueError):
        restore_poisson_tv(
            y, lambda z: z, lambda x, _: x * float("nan"), noise_sigma=0.03, lambda_tv=0
        )
    with pytest.raises(RuntimeError, match="nonfinite"):
        poisson_tv_prox(y, lambda z: z + torch.sqrt((z - 0.5).abs()), y, **base)


def test_cosine_decay_settles_where_constant_lr_jitters():
    y = torch.full((3, 6, 6), 0.2, dtype=torch.float64)
    y[..., 3:] = 0.8  # an edge: near-nonsmooth TV (eps 1e-4) makes constant-lr Adam jitter
    prior = torch.full_like(y, 0.5)
    kw = dict(beta=2.0, shot_scale=0.3, lambda_tv=2.0, lr=0.05, max_steps=400, eps_tv=1e-4)
    flat = poisson_tv_prox(y, lambda z: z, prior, kkt_tolerance=1e-12, **kw)
    cosine = poisson_tv_prox(y, lambda z: z, prior, kkt_tolerance=1e-12, cosine=True, **kw)
    assert cosine.projected_kkt < 0.1 * flat.projected_kkt
