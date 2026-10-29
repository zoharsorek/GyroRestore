import pytest
import torch
from conftest import dense_blur

from gyrorestore.operator import MotionBlur


def test_operation_counting(motion_case):
    assert motion_case.calls == {"forward": 0, "adjoint": 0}
    image = torch.ones(1, *motion_case.shape, dtype=motion_case.weights.dtype)
    motion_case.forward(image)
    motion_case.adjoint(image)
    motion_case.forward(image)
    assert motion_case.calls == {"forward": 2, "adjoint": 1}


def test_identity_and_known_translation():
    pose = torch.eye(3, dtype=torch.float64)[None]
    weights = torch.ones(1, dtype=torch.float64)
    x = torch.arange(20, dtype=torch.float64).reshape(1, 4, 5)
    identity = MotionBlur(pose, weights, (4, 5))
    torch.testing.assert_close(identity.forward(x), x)
    torch.testing.assert_close(identity.adjoint(x), x)
    assert identity.blur_magnitude().count_nonzero() == 0
    pose = pose.clone()
    pose[0, 0, 2] = 0.25
    shifted = MotionBlur(pose, weights, (4, 5))
    torch.testing.assert_close(
        shifted.forward(x)[:, :, :-1], 0.75 * x[:, :, :-1] + 0.25 * x[:, :, 1:]
    )
    assert shifted.forward(x)[:, :, -1].count_nonzero() == 0
    pose[0, 0, 2] = 1
    shifted = MotionBlur(pose, weights, (4, 5))
    torch.testing.assert_close(shifted.forward(x)[:, :, :-1], x[:, :, 1:])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_forward_transpose_against_independent_matrix(motion_case, dtype):
    op = MotionBlur(
        motion_case.homographies.to(dtype), motion_case.weights.to(dtype), motion_case.shape
    )
    matrix = dense_blur(op.homographies, op.weights, op.shape, op.mask)
    x, y = torch.randn(2, *op.shape, dtype=dtype), torch.randn(2, *op.shape, dtype=dtype)
    tol = 1e-9 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        op.forward(x).flatten(1), x.flatten(1) @ matrix.T, atol=tol, rtol=tol
    )
    torch.testing.assert_close(op.adjoint(y).flatten(1), y.flatten(1) @ matrix, atol=tol, rtol=tol)
    assert abs(float((op.forward(x) * y).sum() - (x * op.adjoint(y)).sum())) < tol
    torch.testing.assert_close(
        op.forward(2 * x - 3 * y), 2 * op.forward(x) - 3 * op.forward(y), atol=tol, rtol=tol
    )
    torch.testing.assert_close(op.forward(torch.ones_like(x)), op.mask.expand_as(x).to(dtype))


def test_gradients_and_mask(motion_case):
    op = motion_case
    x = torch.randn(1, *op.shape, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(op.forward, (x,))
    assert torch.autograd.gradcheck(op.adjoint, (x,))
    poses = op.homographies.clone().requires_grad_()
    fixed_mask = torch.zeros(op.shape, dtype=torch.bool)
    fixed_mask[1:-1, 1:-1] = True
    assert torch.autograd.gradcheck(
        lambda p: MotionBlur(p, op.weights, op.shape, mask=fixed_mask).forward(x), (poses,)
    )
    assert (op.blur_magnitude()[op.mask] > 0).all()


def test_zero_extension_negative_depth_and_zero_weights():
    poses = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    poses[1, 2, 2] = -1
    mask = torch.ones(3, 4, dtype=torch.bool)
    x = torch.ones(1, 3, 4, dtype=torch.float64)
    op = MotionBlur(poses, torch.tensor([0.5, 0.5], dtype=torch.float64), (3, 4), mask=mask)
    torch.testing.assert_close(op.forward(x), 0.5 * x)
    op = MotionBlur(poses, torch.tensor([1.0, 0.0], dtype=torch.float64), (3, 4))
    torch.testing.assert_close(op.forward(x), x)


@pytest.mark.parametrize(
    "case", ["poses", "finite", "weights", "dtype", "negative", "sum", "shape", "mask", "empty"]
)
def test_invalid_operator(case):
    poses = torch.eye(3, dtype=torch.float64)[None]
    weights = torch.ones(1, dtype=torch.float64)
    shape = (3, 4)
    kwargs = {}
    if case == "poses":
        poses = poses[0]
    if case == "finite":
        poses[0, 0, 0] = float("nan")
    if case == "weights":
        weights = weights[:0]
    if case == "dtype":
        weights = weights.float()
    if case == "negative":
        weights = -weights
    if case == "sum":
        weights = 2 * weights
    if case == "shape":
        shape = (1, 4)
    if case == "mask":
        kwargs["mask"] = torch.ones(shape)
    if case == "empty":
        kwargs["mask"] = torch.zeros(shape, dtype=torch.bool)
    with pytest.raises(ValueError):
        MotionBlur(poses, weights, shape, **kwargs)


@pytest.mark.parametrize("x", [torch.zeros(3, 4), torch.zeros(1, 3, 4), torch.zeros(1, 5, 6)])
def test_invalid_images(motion_case, x):
    with pytest.raises(ValueError):
        motion_case.forward(x)


def test_small_blur_magnitude_at_large_pixel_coordinates():
    poses = torch.eye(3).repeat(2, 1, 1)
    poses[0, 0, 2] = -0.125
    poses[1, 0, 2] = 0.125
    op = MotionBlur(poses, torch.tensor([0.5, 0.5]), (3, 2048))
    torch.testing.assert_close(
        op.blur_magnitude()[op.mask], torch.full((int(op.mask.sum()),), 0.125), atol=1e-6, rtol=0
    )


def test_fixed_pose_gradients_use_the_transpose_and_match_plain_autograd():
    poses = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([-0.4, 0.0, 0.7])
    poses[:, 1, 2] = torch.tensor([0.3, 0.0, -0.2])
    weights = torch.full((3,), 1 / 3, dtype=torch.float64)
    fixed = MotionBlur(poses, weights, (6, 7))
    plain = MotionBlur(poses.clone().requires_grad_(), weights, (6, 7), mask=fixed.mask)
    for method in ("forward", "adjoint"):
        image = torch.rand(2, 6, 7, dtype=torch.float64, requires_grad=True)
        probe = torch.rand(2, 6, 7, dtype=torch.float64)
        (getattr(fixed, method)(image) * probe).sum().backward()
        ours, image.grad = image.grad.clone(), None
        (getattr(plain, method)(image) * probe).sum().backward()
        torch.testing.assert_close(ours, image.grad)


def test_cached_stencils_equal_streaming_and_stay_adjoint(monkeypatch):
    import gyrorestore.operator as module

    poses = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1)
    poses[:, 0, 2] = torch.tensor([-1.3, -0.2, 0.4, 1.1])
    poses[:, 1, 2] = torch.tensor([0.5, 0.1, -0.3, -0.7])
    weights = torch.tensor([0.1, 0.4, 0.3, 0.2], dtype=torch.float64)
    monkeypatch.setattr(module, "BLOCK_ENTRIES", 2 * 4 * 63)  # two poses per block
    cached = MotionBlur(poses, weights, (7, 9))
    image, probe = (torch.rand(2, 7, 9, dtype=torch.float64) for _ in range(2))
    forward, adjoint = cached.forward(image), cached.adjoint(probe)
    assert cached._cache is not None and len(cached._cache) == 2
    monkeypatch.setattr(module, "CACHE_ENTRIES", 0)
    streamed = MotionBlur(poses, weights, (7, 9))
    torch.testing.assert_close(forward, streamed.forward(image), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(adjoint, streamed.adjoint(probe), rtol=1e-12, atol=1e-12)
    assert streamed._cache is None
    torch.testing.assert_close((forward * probe).sum(), (image * adjoint).sum())


def test_cache_limit_is_per_operator():
    poses = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    weights = torch.full((2,), 0.5, dtype=torch.float64)
    small = MotionBlur(poses, weights, (4, 5), cache_entries=0)
    small.forward(torch.rand(1, 4, 5, dtype=torch.float64))
    assert small._cache is None


def test_blockwise_cache_build_is_bit_exact(monkeypatch):
    """019 §32: the cache is built one block at a time (bounded memory) ≡ the all-at-once build."""
    import gyrorestore.operator as module

    g = torch.Generator().manual_seed(4)
    poses = torch.eye(3).repeat(7, 1, 1)
    poses[:, :2, 2] = torch.randn(7, 2, generator=g)
    weights = torch.rand(7, generator=g)
    weights = weights / weights.sum()
    monkeypatch.setattr(module, "BLOCK_ENTRIES", 3 * 4 * 99)  # three poses per block
    op = MotionBlur(poses, weights, (9, 11))
    stencils = [op._stencil(p)[:2] for p in poses]
    folded = [(i, c * w) for (i, c), w in zip(stencils, weights, strict=True)]
    want = [(torch.cat([i for i, _ in b]), torch.cat([c for _, c in b]))
            for b in (folded[k : k + 3] for k in range(0, 7, 3))]  # fmt: skip
    got = op._cached()
    assert len(got) == len(want) == 3
    assert all(
        torch.equal(a, c) and torch.equal(b, d) for (a, b), (c, d) in zip(got, want, strict=True)
    )
