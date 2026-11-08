"""Independent dense references for new schedule controls and fixed-stencil precision."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import dense_blur

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s69_controls import ARMS, cpu_from_stencils, frozen_stencils, path, restore

from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import restore_pnp


@pytest.mark.parametrize("arm", list(ARMS))
def test_control_paths_against_independent_dense_solves(motion_case, arm):
    op = motion_case
    y = torch.rand(1, *op.shape, dtype=torch.float64)
    h = dense_blur(op.homographies, op.weights, op.shape, op.mask)
    expected = y.flatten()
    levels = np.geomspace(49 / 255, 0.005, 8)
    rhos = np.maximum(0.23 * 0.005**2 / levels**2, ARMS[arm]["rho_floor"])
    for rho in rhos:
        expected = (
            torch.linalg.solve(
                h.T @ h + rho * torch.eye(y.numel(), dtype=torch.float64),
                h.T @ y.flatten() + rho * expected,
            )
            * 0.9
        )
    captured = []
    result, rows = restore(
        y, op, lambda x, s: x * 0.9, arm, lambda x, z, r: captured.append((x, z, r)), cap=500
    )
    torch.testing.assert_close(result.flatten(), expected, atol=3e-5, rtol=3e-5)
    assert len(captured) == 8 and all(r["converged"] for r in rows)
    p, sigmas = path(arm)
    np.testing.assert_allclose(sigmas, np.maximum(levels, ARMS[arm]["sigma_floor"]), rtol=1e-6)
    assert min(p) >= ARMS[arm]["rho_floor"]


def test_repeated_path_matches_existing_implementation(motion_case):
    op = motion_case
    y = torch.rand(1, *op.shape, dtype=torch.float64)
    actual, _ = restore(y, op, lambda x, s: x * 0.9, "repeat_loose", lambda *args: None)
    expected = restore_pnp(
        y,
        op.forward,
        op.adjoint,
        lambda x, s: x * 0.9,
        noise_sigma=0.005,
        mask=op.mask[None],
        stages=8,
        cg_steps=1500,
    )
    torch.testing.assert_close(actual, expected.image, atol=0, rtol=0)


def test_frozen_float32_stencils_preserve_coefficients_in_double():
    poses = torch.eye(3).repeat(2, 1, 1)
    poses[1, 0, 2] = 0.3
    op = MotionBlur(poses, torch.tensor([0.4, 0.6]), (5, 6), cache_entries=10000)
    blocks = frozen_stencils(op)
    record = dict(poses=poses, masses=op.weights, shape=op.shape, support=op.mask)
    double = cpu_from_stencils(record, blocks)
    h = torch.zeros(30, 30, dtype=torch.float64)
    for indices, coeff in blocks:
        for stencil in range(indices.shape[0]):
            for pixel in range(30):
                h[pixel, int(indices[stencil, pixel])] += float(coeff[stencil, pixel])
    h *= op.mask.flatten()[:, None]
    x = torch.randn(1, 5, 6, dtype=torch.float64)
    torch.testing.assert_close(double.forward(x).flatten(), h @ x.flatten(), atol=1e-15, rtol=1e-15)
    torch.testing.assert_close(
        double.adjoint(x).flatten(), h.T @ x.flatten(), atol=1e-15, rtol=1e-15
    )
    assert all(
        torch.equal(c.double(), d[1]) for (_, c), d in zip(blocks, double._cache, strict=True)
    )
