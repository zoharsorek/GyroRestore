"""G4: independent dense equations, analytic TV and circular Wiener controls."""

import pytest
import torch

from gyrorestore.baselines import (
    center_psf,
    gradient,
    gradient_adjoint,
    tikhonov,
    tv_restore,
    wiener,
)
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise


def identity(shape=(3, 4)):
    return MotionBlur(
        torch.eye(3, dtype=torch.float64)[None], torch.ones(1, dtype=torch.float64), shape
    )


def test_gradient_adjoint_and_neumann_boundary():
    x = torch.arange(12, dtype=torch.float64).reshape(1, 3, 4)
    g = gradient(x)
    assert not g[0, :, :, -1].any() and not g[1, :, -1, :].any()
    q = torch.randn_like(g)
    torch.testing.assert_close((g * q).sum(), (x * gradient_adjoint(q)).sum())
    assert not gradient(torch.ones_like(x)).any()


@pytest.mark.parametrize("regularizer", ["identity", "gradient"])
def test_tikhonov_dense_reference(regularizer):
    op = identity()
    y = torch.linspace(0, 1, 12, dtype=torch.float64).reshape(1, 3, 4)
    variance = torch.linspace(0.2, 1, 12, dtype=y.dtype).reshape_as(y)
    noise = LowRankNoise(variance)
    # Independent first-difference incidence matrix, not the production gradient.
    rows = []
    for i in range(12):
        for j in ([i + 1] if i % 4 < 3 else []) + ([i + 4] if i < 8 else []):
            row = torch.zeros(12, dtype=y.dtype)
            row[j], row[i] = 1, -1
            rows.append(row)
    d = torch.stack(rows) if regularizer == "gradient" else torch.eye(12, dtype=y.dtype)
    matrix = (
        torch.diag(1 / variance.flatten()) + 0.3 * d.T @ d + 1e-6 * torch.eye(12, dtype=y.dtype)
    )
    expected = torch.linalg.solve(matrix, (y / variance).flatten())
    result = tikhonov(y, op, noise, strength=0.3, regularizer=regularizer, steps=40, rtol=1e-11)
    torch.testing.assert_close(result.image.flatten(), expected, atol=1e-10, rtol=1e-10)
    assert result.converged


def test_tv_analytic_solution_and_iteration_limit():
    y = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]], dtype=torch.float64)
    op = identity((2, 2))
    noise = LowRankNoise(torch.ones_like(y))
    result = tv_restore(y, op, noise, strength=0.1, steps=150, tolerance=1e-8)
    torch.testing.assert_close(
        result.image, torch.tensor([[[0.1, 0.9], [0.1, 0.9]]], dtype=y.dtype), atol=1e-7, rtol=1e-7
    )
    assert result.converged and result.linear_converged
    limited = tv_restore(y, op, noise, strength=0.1, steps=1)
    assert not limited.converged and limited.iterations == 1
    scaled = tv_restore(
        y, op, LowRankNoise(torch.ones_like(y) * 0.01), strength=10, steps=150, tolerance=1e-8
    )
    torch.testing.assert_close(scaled.image, result.image, atol=1e-6, rtol=1e-6)
    stiff = tv_restore(y, op, noise, strength=0.1, rho=1e6, steps=2)
    assert stiff.image.isfinite().all() and not stiff.converged
    underweighted = tv_restore(y, op, noise, strength=0.1, rho=1e-6, steps=2)
    assert underweighted.image.isfinite().all() and not underweighted.converged


def test_center_psf_sign_marginals_and_wiener_dense():
    op = identity((8, 10))
    op = MotionBlur(
        op.homographies.repeat(2, 1, 1), torch.tensor([0.7, 0.3], dtype=torch.float64), op.shape
    )
    op.homographies[1, 0, 2] = 1  # Sample right => convolution kernel left of center.
    psf = center_psf(op)
    assert psf.sum() == 1
    assert psf[psf.shape[0] // 2, psf.shape[1] // 2 - 1] == 0.3
    torch.testing.assert_close(
        center_psf(op, separable=True), psf.sum(1)[:, None] * psf.sum(0)[None]
    )
    y = torch.randn(1, 8, 10, dtype=torch.float64)

    def circular(x):
        return 0.7 * x + 0.3 * torch.roll(x, -1, -1)

    matrix = torch.stack(
        [circular(v.reshape_as(y)).flatten() for v in torch.eye(y.numel(), dtype=y.dtype)], 1
    )
    expected = torch.linalg.solve(
        matrix.T @ matrix + 0.05 * torch.eye(y.numel(), dtype=y.dtype), matrix.T @ y.flatten()
    )
    torch.testing.assert_close(
        wiener(y, psf, strength=0.05).flatten(), expected, atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize(
    "kwargs", [{"strength": 0}, {"strength": float("nan")}, {"regularizer": "unknown"}]
)
def test_invalid_tikhonov(kwargs):
    y = torch.ones(1, 3, 4, dtype=torch.float64)
    with pytest.raises(ValueError):
        tikhonov(y, identity(), LowRankNoise(y), **kwargs)


@pytest.mark.parametrize("kwargs", [{"strength": 0}, {"rho": 0}, {"steps": 0}, {"tolerance": 0}])
def test_invalid_tv(kwargs):
    y = torch.ones(1, 3, 4, dtype=torch.float64)
    with pytest.raises(ValueError):
        tv_restore(y, identity(), LowRankNoise(y), **kwargs)


@pytest.mark.parametrize(
    "psf,strength",
    [
        (torch.ones(2, 2), 0.1),
        (torch.ones(9, 9) / 81, 0.1),
        (torch.ones(1, 1), 0),
        (torch.tensor([[-1.0]]), 0.1),
    ],
)
def test_invalid_wiener(psf, strength):
    with pytest.raises(ValueError):
        wiener(torch.ones(1, 4, 6), psf, strength=strength)
