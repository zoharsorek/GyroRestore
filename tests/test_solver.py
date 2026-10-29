import pytest
import torch
from conftest import dense_blur

from gyrorestore.solver import conjugate_gradient, data_step
from gyrorestore.uncertainty import LowRankNoise


def test_cg_dense_solution_gradient_and_iteration_limit():
    a = torch.tensor([[4.0, 1], [1, 3]], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    result = conjugate_gradient(lambda x: a @ x, b, steps=4, rtol=1e-12)
    assert result.converged and result.iterations == 2
    torch.testing.assert_close(result.image, torch.linalg.solve(a, b))
    assert torch.autograd.gradcheck(
        lambda rhs: conjugate_gradient(lambda x: a @ x, rhs, steps=4).image, (b,)
    )
    limited = conjugate_gradient(lambda x: a @ x, b, steps=1, rtol=1e-12)
    assert not limited.converged and limited.iterations == 1
    zero = conjugate_gradient(lambda x: a @ x, torch.zeros_like(b))
    assert zero.converged and zero.iterations == 0


def test_data_step_matches_dense_normal_equations(motion_case):
    op = motion_case
    h = dense_blur(op.homographies, op.weights, op.shape, op.mask)
    y = torch.randn(1, *op.shape, dtype=torch.float64)
    v = torch.randn_like(y)
    beta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    variance = torch.ones_like(y) * 0.2
    modes = torch.randn(2, *y.shape, dtype=torch.float64) * 0.1
    noise = LowRankNoise(variance, modes, mask=op.mask[None])
    indices = op.mask.flatten()
    u = modes.flatten(1)[:, indices].T
    precision = torch.linalg.inv(torch.diag(variance.flatten()[indices]) + u @ u.T)
    h = h[indices]
    lhs = h.T @ precision @ h + beta * torch.eye(y.numel(), dtype=y.dtype)
    rhs = h.T @ precision @ y.flatten()[indices] + beta * v.flatten()
    result = data_step(op, y, v, beta, noise, steps=60, rtol=1e-12)
    torch.testing.assert_close(
        result.image.flatten(), torch.linalg.solve(lhs, rhs), atol=1e-9, rtol=1e-9
    )
    assert result.converged
    assert torch.autograd.gradcheck(
        lambda b: data_step(op, y, v, b, noise, steps=60, rtol=1e-12).image, (beta,)
    )


@pytest.mark.parametrize(
    "kwargs", [{"steps": 0}, {"rtol": -1}, {"atol": -1}, {"initial": torch.ones(2)}]
)
def test_invalid_solver_configuration(kwargs):
    with pytest.raises(ValueError):
        conjugate_gradient(lambda x: x, torch.ones(3), **kwargs)


def test_solver_rejects_invalid_values_and_non_spd():
    with pytest.raises(ValueError):
        conjugate_gradient(lambda x: x, torch.ones(3, dtype=torch.long))
    with pytest.raises(ValueError):
        conjugate_gradient(lambda x: -x, torch.ones(3))
    with pytest.raises(ValueError):
        conjugate_gradient(lambda x: x * float("nan"), torch.ones(3))


@pytest.mark.parametrize("beta", [0.0, -1.0, float("nan")])
def test_invalid_penalty(motion_case, beta):
    y = torch.ones(1, *motion_case.shape, dtype=torch.float64)
    with pytest.raises(ValueError):
        data_step(motion_case, y, y, torch.tensor(beta), LowRankNoise(y))


def test_true_residual_restart_prevents_premature_float32_convergence():
    generator = torch.Generator().manual_seed(2)
    q = torch.linalg.qr(torch.randn(16, 16, generator=generator))[0]
    matrix = q @ torch.diag(torch.logspace(0, 3, 16)) @ q.T
    rhs = torch.randn(16, generator=generator)
    result = conjugate_gradient(lambda x: matrix @ x, rhs, steps=200, rtol=1e-5)
    # The former recurrence stopped at 31 iterations with a true relative error > 2e-5.
    assert result.converged and result.iterations < 200
    assert float((rhs - matrix @ result.image).norm()) <= 1e-5 * float(rhs.norm())
    reference = torch.linalg.solve(matrix.double(), rhs.double())
    torch.testing.assert_close(result.image.double(), reference, atol=2e-5, rtol=1e-4)


def test_unchecked_cg_matches_checked_and_survives_zero_rhs():
    torch.manual_seed(0)
    a = torch.rand(6, 6, dtype=torch.float64)
    a = a @ a.T + 6 * torch.eye(6, dtype=torch.float64)
    b = torch.rand(6, dtype=torch.float64)
    checked = conjugate_gradient(lambda v: a @ v, b, steps=50, rtol=1e-12)
    unchecked = conjugate_gradient(lambda v: a @ v, b, steps=12, rtol=1e-12, check=False)
    torch.testing.assert_close(unchecked.image, checked.image)
    assert unchecked.converged and unchecked.iterations == 12
    zero = conjugate_gradient(lambda v: a @ v, torch.zeros(6, dtype=torch.float64), steps=3,
                              check=False)  # fmt: skip
    assert zero.image.isfinite().all() and zero.converged
    with pytest.raises(ValueError):
        conjugate_gradient(lambda v: v * float("nan"), b, steps=2, check=False)


def test_unchecked_cg_has_finite_gradients_after_exact_convergence():
    z = torch.rand(4, dtype=torch.float64, requires_grad=True)
    result = conjugate_gradient(lambda v: v, z, initial=z, steps=3, check=False)
    result.image.sum().backward()
    assert z.grad.isfinite().all()


def test_unchecked_cg_freezes_after_convergence_instead_of_drifting():
    # 018 smoke (12 Oct): 300 forced unchecked steps on a float32 blur system gave 5.2 dB;
    # past convergence the step ratios are round-off. Converged entries must freeze.
    generator = torch.Generator().manual_seed(2)
    q = torch.linalg.qr(torch.randn(16, 16, generator=generator))[0]
    matrix = q @ torch.diag(torch.logspace(0, 3, 16)) @ q.T
    rhs = torch.randn(16, generator=generator)
    reference = torch.linalg.solve(matrix.double(), rhs.double())
    images = [
        conjugate_gradient(lambda x: matrix @ x, rhs, steps=n, rtol=1e-5, check=False).image
        for n in (40, 300, 1000)
    ]
    # frozen: more steps change nothing; accurate to the recurrence (no true-residual restart,
    # which would need a host sync), so a looser tolerance than the checked path
    assert torch.equal(images[0], images[1]) and torch.equal(images[1], images[2])
    torch.testing.assert_close(images[2].double(), reference, atol=1e-3, rtol=1e-3)


def test_unchecked_cg_on_a_blur_system_matches_checked_at_many_steps(motion_case):
    op = motion_case
    y = torch.rand(3, *op.shape, generator=torch.Generator().manual_seed(1)).float()
    op32 = type(op)(op.homographies.float(), op.weights.float(), op.shape)
    apply = lambda v: op32.adjoint(op32.forward(v)) + 0.01 * v  # noqa: E731
    rhs = op32.adjoint(y)
    checked = conjugate_gradient(apply, rhs, initial=y, steps=300, rtol=1e-5)
    unchecked = conjugate_gradient(apply, rhs, initial=y, steps=300, rtol=1e-5, check=False)
    torch.testing.assert_close(unchecked.image, checked.image, atol=1e-3, rtol=1e-3)


def reference_cg(apply, rhs, *, initial=None, steps=20, rtol=1e-6, atol=1e-10, **_):
    """The check=True CG as committed before 019 §32's pair savings (cfc6d58), verbatim."""
    from gyrorestore.solver import CGResult

    x = torch.zeros_like(rhs) if initial is None else initial
    residual = rhs - apply(x)
    direction = residual
    squared = residual.square().sum()
    threshold = max(atol, rtol * float(rhs.detach().norm()))
    count = 0
    while float(squared.detach().sqrt()) > threshold and count < steps:
        product = apply(direction)
        denominator = (direction * product).sum()
        alpha = squared / denominator
        x = x + alpha * direction
        residual = residual - alpha * product
        next_squared = residual.square().sum()
        direction = residual + (next_squared / squared) * direction
        squared = next_squared
        count += 1
        if float(squared.detach().sqrt()) <= threshold:
            residual = rhs - apply(x)
            squared = residual.square().sum()
            direction = residual
    norm = float((rhs - apply(x)).detach().norm())
    return CGResult(x, count, norm, norm <= threshold)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pair_savings_are_bit_exact_and_save_applies(warm, dtype):
    """019 §32 item 3: no apply(0), the final true residual reused, initial_residual honoured."""
    from gyrorestore.solver import conjugate_gradient

    g = torch.Generator().manual_seed(3)
    a = torch.randn(40, 40, generator=g, dtype=dtype)
    matrix = a @ a.T + 0.5 * torch.eye(40, dtype=dtype)
    rhs = torch.randn(40, generator=g, dtype=dtype)
    initial = torch.randn(40, generator=g, dtype=dtype) if warm else None
    calls = {"new": 0, "old": 0}

    def counted(key):
        def apply(x):
            calls[key] += 1
            return matrix @ x

        return apply

    new = conjugate_gradient(counted("new"), rhs, initial=initial, steps=200, rtol=1e-5)
    old = reference_cg(counted("old"), rhs, initial=initial, steps=200, rtol=1e-5)
    assert torch.equal(new.image, old.image) and new.iterations == old.iterations
    assert new.residual_norm == old.residual_norm and new.converged == old.converged
    assert calls["new"] == calls["old"] - (1 if warm else 2)
    assert torch.equal(new.residual, rhs - matrix @ new.image)
    again = conjugate_gradient(counted("new"), rhs, initial=new.image, steps=200, rtol=1e-6,
                               initial_residual=new.residual)  # fmt: skip
    ref = reference_cg(counted("old"), rhs, initial=new.image, steps=200, rtol=1e-6)
    assert torch.equal(again.image, ref.image) and again.iterations == ref.iterations
