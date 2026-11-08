"""Independent subpixel integration and transpose checks for §58."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s58_sampling import footprint

from gyrorestore.operator import MotionBlur


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_footprint_matches_dense_grid_reference_and_transpose(factor):
    torch.manual_seed(58)
    shape = (9, 11)
    h = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    h[1] = torch.tensor([[1.01, 0.02, 0.3], [-0.01, 0.99, -0.2], [0.001, -0.001, 1.0]])
    w = torch.tensor([0.3, 0.7], dtype=torch.float64)
    hh, ww = footprint(h, w, factor)
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[2:-2, 2:-2] = True
    op = MotionBlur(hh, ww, shape, mask=mask)
    x = torch.randn(2, *shape, dtype=torch.float64, requires_grad=True)
    yy, xx = torch.meshgrid(
        torch.arange(9, dtype=torch.float64), torch.arange(11, dtype=torch.float64), indexing="ij"
    )
    ref = torch.zeros_like(x)
    for k in range(2):
        for j in range(factor):
            for i in range(factor):
                pts = torch.stack(
                    (
                        xx + (i + 0.5) / factor - 0.5,
                        yy + (j + 0.5) / factor - 0.5,
                        torch.ones_like(xx),
                    )
                )
                q = torch.einsum("ij,jhw->ihw", h[k], pts)
                grid = torch.stack((2 * q[0] / q[2] / 10 - 1, 2 * q[1] / q[2] / 8 - 1), -1)
                ref = (
                    ref
                    + w[k] / factor**2 * F.grid_sample(x[None], grid[None], align_corners=True)[0]
                )
    ref = ref * mask
    torch.testing.assert_close(op.forward(x), ref, atol=2e-14, rtol=2e-14)
    v = torch.randn_like(x)
    expected = torch.autograd.grad((ref * v).sum(), x)[0]
    torch.testing.assert_close(op.adjoint(v), expected, atol=2e-14, rtol=2e-14)
    torch.testing.assert_close(op.forward(torch.ones_like(x)), mask.expand_as(x).double())


def test_identity_response_is_explicit_box_smoothing():
    h = torch.eye(3, dtype=torch.float64)[None]
    w = torch.ones(1, dtype=torch.float64)
    hh, ww = footprint(h, w, 2)
    x = torch.zeros(1, 9, 9, dtype=torch.float64)
    x[0, 4, 4] = 1
    op = MotionBlur(hh, ww, (9, 9))
    expected = torch.zeros_like(x)
    k = torch.tensor([0.125, 0.75, 0.125], dtype=x.dtype)
    expected[0, 3:6, 3:6] = k[:, None] * k[None]
    torch.testing.assert_close(op.forward(x), expected)
    with pytest.raises(ValueError):
        footprint(h, w, 0)


def test_temporal_refinement_recovers_exact_piecewise_linear_exposure():
    # A 16-pixel constant translation integrates each linear segment exactly.
    # Coarse two-pixel steps miss the odd samples; half-pixel steps resolve them.
    x = torch.cos(2 * torch.pi * 0.4 * torch.arange(64, dtype=torch.float64))
    image = x[None, None].expand(1, 9, -1).contiguous()
    kernel = torch.ones(17, dtype=x.dtype) / 16
    kernel[[0, -1]] *= 0.5
    exact = F.conv1d(x[None, None], kernel[None, None])[0, 0]
    errors = []
    for n in (9, 33):
        h = torch.eye(3, dtype=x.dtype).repeat(n, 1, 1)
        h[:, 0, 2] = torch.linspace(-8, 8, n, dtype=x.dtype)
        w = torch.ones(n, dtype=x.dtype)
        w[[0, -1]] = 0.5
        w /= w.sum()
        op = MotionBlur(h, w, (9, 64))
        out = op.forward(image)[0, 4, 8:-8]
        errors.append(float((out - exact).abs().max()))
    assert errors[0] > 0.05
    assert errors[1] < 1e-14
