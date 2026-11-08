"""Independent dense/grid_sample references for spatial integration and solver gradients."""

import pytest
import torch
from torch.nn import functional as F

from gyrorestore.operator import MotionBlur
from gyrorestore.spatial_blur import SpatialMotionBlur, SpatialSolve


def problem():
    torch.manual_seed(56)
    shape = (6, 7)
    poses = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([0.23, -0.37, 0.44])
    poses[:, 1, 2] = torch.tensor([0.31, 0.21, -0.28])
    masses = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    alpha = torch.randn(3, *shape, dtype=torch.float64).softmax(0)
    return poses, masses, alpha, shape


def dense(poses, alpha, mask):
    """Sample every basis image using a separate PyTorch interpolation implementation."""
    h, w = mask.shape
    y, x = torch.meshgrid(
        torch.arange(h, dtype=poses.dtype), torch.arange(w, dtype=poses.dtype), indexing="ij"
    )
    p = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    basis = torch.eye(h * w, dtype=poses.dtype).reshape(1, h * w, h, w)
    result = torch.zeros_like(basis)
    for pose, a in zip(poses, alpha, strict=True):
        q = pose @ p
        grid = torch.stack((2 * q[0] / q[2] / (w - 1) - 1, 2 * q[1] / q[2] / (h - 1) - 1), -1)
        result = result + a * F.grid_sample(basis, grid.reshape(1, h, w, 2), align_corners=True)
    return (result[0] * mask).flatten(1).T


@pytest.mark.parametrize("cache,gather", [(0, False), (100000, False), (100000, True)])
def test_forward_transpose_diagonal_and_linear_input_gradient(cache, gather):
    h, w, a, shape = problem()
    op = SpatialMotionBlur(h, w, a, shape, cache_entries=cache, gather_adjoint=gather)
    matrix = dense(h, a, op.mask)
    x = torch.randn(2, *shape, dtype=h.dtype, requires_grad=True)
    y = torch.randn_like(x)
    torch.testing.assert_close(
        op.forward(x).flatten(1), x.flatten(1) @ matrix.T, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        op.adjoint(y).flatten(1), y.flatten(1) @ matrix, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        op.forward(torch.ones_like(x)), op.mask.expand_as(x).to(x), atol=1e-12, rtol=1e-12
    )
    (op.forward(x) * y).sum().backward()
    torch.testing.assert_close(x.grad, op.adjoint(y), atol=1e-12, rtol=1e-12)
    support = op.mask.clone()
    support[2, 3] = False
    d, own = op.diagonal(support, rows=5)
    masked = support.flatten()[:, None] * matrix
    torch.testing.assert_close(d.flatten(), (matrix.T @ masked).diag(), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(own.flatten(), masked.diag(), atol=1e-12, rtol=1e-12)
    c, rho = torch.tensor(0.4), torch.tensor(0.2)
    variance = (c**2 * d + 2 * c * rho * own + rho**2) / (c * d + rho) ** 2
    torch.testing.assert_close(
        op.noise_factor(support, c, rho), (variance / variance.mean()).sqrt().clamp(0.5, 2)
    )
    op.drop_cache()
    assert op._cache is op._transpose is None


def test_baseline_matches_legacy_and_validates_weights():
    h, w, a, shape = problem()
    a = w[:, None, None].expand(-1, *shape)
    old = MotionBlur(h, w, shape)
    new = SpatialMotionBlur(h, w, a, shape)
    x = torch.rand(3, *shape, dtype=h.dtype)
    torch.testing.assert_close(old.forward(x), new.forward(x), atol=0, rtol=0)
    torch.testing.assert_close(old.adjoint(x), new.adjoint(x), atol=0, rtol=0)
    for bad in (a[:, :2], a.float(), -a, a * 2, a * float("nan")):
        with pytest.raises(ValueError):
            SpatialMotionBlur(h, w, bad, shape)
    zero_mass = torch.tensor([0.0, 0.5, 0.5], dtype=h.dtype)
    with pytest.raises(ValueError, match="zero-mass"):
        SpatialMotionBlur(h, zero_mass, a, shape)


def test_implicit_pose_weight_and_parameter_gradients_match_dense_solve():
    h, w, a, shape = problem()
    shift = torch.tensor(0.23, dtype=h.dtype, requires_grad=True)
    poses = h.clone()
    poses[0, 0, 2] = shift
    logits = a.log().requires_grad_()
    alpha = logits.softmax(0)
    c = torch.tensor(0.6, dtype=h.dtype, requires_grad=True)
    rho = torch.tensor(0.3, dtype=h.dtype, requires_grad=True)
    op = SpatialMotionBlur(poses, w, alpha, shape)
    mask = op.mask[None].to(h.dtype)
    y, g = torch.randn(1, *shape, dtype=h.dtype), torch.randn(1, *shape, dtype=h.dtype)
    stats = {}
    actual = SpatialSolve.apply(c, rho, y, mask, poses, alpha, op, 300, stats)
    grads = torch.autograd.grad((actual * g).sum(), (c, rho, shift, logits), retain_graph=True)
    matrix = dense(poses, alpha, op.mask)
    normal = c * matrix.T @ matrix + rho * torch.eye(shape[0] * shape[1], dtype=h.dtype)
    rhs = c * matrix.T @ y.flatten() + rho * y.flatten()
    expected = torch.linalg.solve(normal, rhs).reshape_as(y)
    reference = torch.autograd.grad((expected * g).sum(), (c, rho, shift, logits))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    for got, want in zip(grads, reference, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-6)
        assert got.abs().sum() > 0
    assert all(stats[k] for k in ("forward_converged", "refine_converged", "adjoint_converged"))


def test_implicit_no_operator_gradient_branch():
    h, w, a, shape = problem()
    op = SpatialMotionBlur(h, w, a, shape)
    c = torch.tensor(0.5, dtype=h.dtype, requires_grad=True)
    rho = c.new_tensor(0.3)
    y = torch.randn(1, *shape, dtype=h.dtype)
    SpatialSolve.apply(c, rho, y, op.mask[None].to(y), h, a, op, 300, {}).square().mean().backward()
    assert c.grad.isfinite()
