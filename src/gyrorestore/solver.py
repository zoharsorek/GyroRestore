"""Differentiable matrix-free solves with explicit convergence diagnostics."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise


@dataclass(frozen=True)
class CGResult:
    image: Tensor
    iterations: int
    residual_norm: float
    converged: bool
    # rhs − apply(image), exactly as a fresh evaluation would give it, when the solve ended on a
    # true-residual check (check=True); None otherwise. Lets a warm-started re-solve skip a pair.
    residual: Tensor | None = None


def conjugate_gradient(
    apply: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    initial: Tensor | None = None,
    steps: int = 20,
    rtol: float = 1e-6,
    atol: float = 1e-10,
    check: bool = True,
    initial_residual: Tensor | None = None,
) -> CGResult:
    """Solve a symmetric positive-definite system; differentiate through executed steps.

    check=False runs exactly `steps` iterations with no per-step host synchronisation
    (for training on accelerators): no early stop, zero-guarded step sizes, and one
    finiteness check at the end.
    initial_residual: rhs − apply(initial) when the caller already has it (e.g. a previous
    solve's CGResult.residual at the same iterate); it must be that exact tensor.
    """
    if steps < 1 or rtol < 0 or atol < 0:
        raise ValueError("steps must be positive and tolerances nonnegative")
    if not rhs.is_floating_point() or not rhs.isfinite().all():
        raise ValueError("rhs must be finite floating point")
    x = torch.zeros_like(rhs) if initial is None else initial
    if x.shape != rhs.shape or x.dtype != rhs.dtype or x.device != rhs.device:
        raise ValueError("initial iterate must match rhs")
    if initial_residual is not None:
        residual = initial_residual
    elif initial is None:  # apply(0) = 0 for a linear operator: rhs − 0 is rhs bit for bit
        residual = rhs
    else:
        residual = rhs - apply(x)
    direction = residual
    squared = residual.square().sum()
    if not check:
        # Freeze once converged (on device, no host sync): past convergence the step ratios
        # are round-off and forced steps drift (018 smoke, 12 Oct: 5.2 dB at 300 steps).
        threshold = torch.clamp(rtol * rhs.detach().norm(), min=atol)
        for _ in range(steps):
            active = squared.detach().sqrt() > threshold
            product = apply(direction)
            denominator = (direction * product).sum()
            alpha = torch.where(active, _safe_ratio(squared, denominator), 0.0)
            x = x + alpha * direction
            residual = residual - alpha * product
            next_squared = residual.square().sum()
            beta = torch.where(active, _safe_ratio(next_squared, squared), 0.0)
            direction = residual + beta * direction
            squared = torch.where(active, next_squared, squared)
        with torch.no_grad():
            norm = float((rhs - apply(x)).norm())
        if not torch.isfinite(torch.tensor(norm)):
            raise ValueError("nonfinite solve result")
        return CGResult(x, steps, norm, norm <= max(atol, rtol * float(rhs.detach().norm())))
    threshold = max(atol, rtol * float(rhs.detach().norm()))
    count = 0
    fresh = True  # residual is rhs − apply(x) exactly (true at the start, and after each check)
    while float(squared.detach().sqrt()) > threshold and count < steps:
        product = apply(direction)
        denominator = (direction * product).sum()
        if not denominator.isfinite() or denominator <= 0:
            raise ValueError("operator is not positive definite or produced nonfinite values")
        alpha = squared / denominator
        x = x + alpha * direction
        residual = residual - alpha * product
        next_squared = residual.square().sum()
        direction = residual + (next_squared / squared) * direction
        squared = next_squared
        count += 1
        fresh = False
        if float(squared.detach().sqrt()) <= threshold:
            # Verify convergence with the true residual; recurrence drift can stop early.
            # Restart within the same iteration budget if roundoff hid remaining error.
            residual = rhs - apply(x)
            squared = residual.square().sum()
            direction = residual
            fresh = True
    true = residual if fresh else rhs - apply(x)  # reuse the check's pair when x is unchanged
    norm = float(true.detach().norm())
    if not torch.isfinite(torch.tensor(norm)):
        raise ValueError("nonfinite solve result")
    return CGResult(x, count, norm, norm <= threshold, true)


def _safe_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    """numerator / denominator where denominator > 0, else 0, with finite gradients."""
    ok = denominator > 0
    safe = torch.where(ok, denominator, torch.ones_like(denominator))
    return torch.where(ok, numerator / safe, torch.zeros_like(numerator))


def data_step(
    operator: MotionBlur,
    observed: Tensor,
    prior: Tensor,
    beta: Tensor,
    noise: LowRankNoise,
    *,
    steps: int = 10,
    rtol: float = 1e-5,
) -> CGResult:
    """Solve (H^T C^-1 H + beta I)x = H^T C^-1 y + beta prior."""
    if beta.numel() != 1 or not beta.isfinite() or beta <= 0:
        raise ValueError("beta must be a finite positive scalar")
    rhs = operator.adjoint(noise.apply(observed)) + beta * prior
    return conjugate_gradient(
        lambda x: operator.adjoint(noise.apply(operator.forward(x))) + beta * x,
        rhs,
        initial=prior,
        steps=steps,
        rtol=rtol,
    )
