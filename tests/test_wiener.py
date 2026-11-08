"""Independent dense solve and analytic no-blur Wiener references."""

import pytest
import torch
import torch.nn.functional as F

from gyrorestore.operator import MotionBlur
from gyrorestore.wiener import wiener_solve


def test_space_variant_masked_solution_matches_independent_dense_inverse():
    torch.manual_seed(59)
    shape = (5, 6)
    h = torch.tensor(
        [[[1.0, 0.04, 0.2], [-0.02, 1.0, 0.3], [0.004, -0.003, 1.0]]], dtype=torch.float64
    )
    mask = torch.ones(shape, dtype=torch.bool)
    mask[0, 0] = False
    op = MotionBlur(h, torch.ones(1, dtype=h.dtype), shape, mask=mask)
    yy, xx = torch.meshgrid(
        torch.arange(5, dtype=h.dtype), torch.arange(6, dtype=h.dtype), indexing="ij"
    )
    q = h[0] @ torch.stack((xx.flatten(), yy.flatten(), torch.ones(30, dtype=h.dtype)))
    grid = torch.stack((2 * q[0] / q[2] / 5 - 1, 2 * q[1] / q[2] / 4 - 1), -1).reshape(1, 5, 6, 2)
    basis = torch.eye(30, dtype=h.dtype).reshape(30, 1, 5, 6)
    matrix = F.grid_sample(basis, grid.expand(30, -1, -1, -1), align_corners=True).flatten(1).T
    matrix = matrix * mask.flatten()[:, None]
    y = torch.randn(2, *shape, dtype=h.dtype)
    expected = torch.linalg.solve(
        matrix.T @ matrix + 0.07 * torch.eye(30, dtype=h.dtype), matrix.T @ y.flatten(1).T
    ).T.reshape_as(y)
    result = wiener_solve(y, op, 0.07, rtol=1e-11)
    assert result.converged
    torch.testing.assert_close(result.image, expected, atol=1e-9, rtol=1e-9)


def test_identity_and_guards():
    h = torch.eye(3, dtype=torch.float64)[None]
    op = MotionBlur(h, torch.ones(1, dtype=h.dtype), (5, 6))
    y = torch.ones(1, 5, 6, dtype=h.dtype)
    torch.testing.assert_close(wiener_solve(y, op, 0.1).image, y / 1.1)
    with pytest.raises(ValueError, match="strength"):
        wiener_solve(y, op, 0)
    with pytest.raises(ValueError, match="mask"):
        wiener_solve(y, op, 0.1, mask=torch.zeros(5, 6, dtype=torch.bool))
