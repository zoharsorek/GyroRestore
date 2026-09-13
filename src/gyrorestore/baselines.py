"""Deterministic controls with explicit objective and boundary conventions."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from gyrorestore.operator import MotionBlur
from gyrorestore.solver import CGResult, conjugate_gradient
from gyrorestore.uncertainty import LowRankNoise


def gradient(image: Tensor) -> Tensor:
    """Forward differences, with zero normal derivative at the far boundaries."""
    return torch.stack(
        (
            F.pad(image[..., 1:] - image[..., :-1], (0, 1)),
            F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1)),
        )
    )


def gradient_adjoint(field: Tensor) -> Tensor:
    x, y = field[0, ..., :-1], field[1, ..., :-1, :]
    return F.pad(x, (1, 0)) - F.pad(x, (0, 1)) + F.pad(y, (0, 0, 1, 0)) - F.pad(y, (0, 0, 0, 1))


def tikhonov(
    observed: Tensor,
    operator: MotionBlur,
    noise: LowRankNoise,
    *,
    strength: float = 1.0,
    regularizer: str = "gradient",
    steps: int = 100,
    rtol: float = 1e-6,
) -> CGResult:
    """Minimize weighted squared residual/2 + strength*||Lx||²/2 + 1e-6*||x||²/2.

    The small declared ridge removes the gradient regularizer's constant nullspace.
    Observation support/zero extension come from the supplied physical operator.
    """
    if not 0 < strength < float("inf") or regularizer not in {"identity", "gradient"}:
        raise ValueError("positive finite strength and identity/gradient regularizer required")

    def normal(x):
        penalty = x if regularizer == "identity" else gradient_adjoint(gradient(x))
        return operator.adjoint(noise.apply(operator.forward(x))) + strength * penalty + 1e-6 * x

    return conjugate_gradient(
        normal, operator.adjoint(noise.apply(observed)), initial=observed, steps=steps, rtol=rtol
    )


@dataclass(frozen=True)
class TVResult:
    image: Tensor
    iterations: int
    primal_norm: float
    dual_norm: float
    converged: bool
    linear_converged: bool
    primal_tolerance: float
    dual_tolerance: float


def tv_restore(
    observed: Tensor,
    operator: MotionBlur,
    noise: LowRankNoise,
    *,
    strength: float = 0.01,
    rho: float | None = None,
    steps: int = 100,
    cg_steps: int = 100,
    tolerance: float = 1e-5,
) -> TVResult:
    """ADMM for weighted data fidelity + isotropic TV, separately per image channel.

    No output clipping. Neumann differences; physical observation boundaries. Report
    both splitting residuals and failures of any inner normal-equation solve.
    """
    if not 0 < strength < float("inf"):
        raise ValueError("TV strength must be positive and finite")
    rho = (strength / float(noise.variance.detach().cpu().median())) ** 0.5 if rho is None else rho
    if not all(0 < v < float("inf") for v in (rho, tolerance)) or steps < 1:
        raise ValueError("TV strength, rho, tolerance and iteration count must be positive")
    x = observed
    z = gradient(x)
    u = torch.zeros_like(z)
    rhs = operator.adjoint(noise.apply(observed))
    linear_converged = True
    for _index in range(steps):
        solve = conjugate_gradient(
            lambda v, penalty=rho: (
                operator.adjoint(noise.apply(operator.forward(v)))
                + penalty * gradient_adjoint(gradient(v))
            ),
            rhs + rho * gradient_adjoint(z - u),
            initial=x,
            steps=cg_steps,
            rtol=1e-10 if observed.dtype == torch.float64 else 1e-6,
        )
        x = solve.image
        linear_converged = linear_converged and solve.converged
        gx = gradient(x)
        v = gx + u
        previous = z
        z = v * (1 - (strength / rho) / v.square().sum(0).sqrt().clamp_min(1e-30)).clamp_min(0)
        u = u + gx - z
        primal = float((gx - z).norm())
        dual = float((rho * gradient_adjoint(z - previous)).norm())
        primal_tolerance = tolerance * (gx.numel() ** 0.5 + max(float(gx.norm()), float(z.norm())))
        dual_tolerance = tolerance * (x.numel() ** 0.5 + float((rho * gradient_adjoint(u)).norm()))
        if primal <= primal_tolerance and dual <= dual_tolerance:
            break
        # Residual balancing changes the splitting penalty, never the TV objective.
        relative_primal, relative_dual = primal / primal_tolerance, dual / dual_tolerance
        if relative_primal > 10 * relative_dual:
            rho, u = 2 * rho, u / 2
        elif relative_dual > 10 * relative_primal:
            rho, u = rho / 2, u * 2
    return TVResult(
        x,
        _index + 1,
        primal,
        dual,
        primal <= primal_tolerance and dual <= dual_tolerance,
        linear_converged,
        primal_tolerance,
        dual_tolerance,
    )


def center_psf(operator: MotionBlur, *, separable: bool = False) -> Tensor:
    """Bilinear deposition of the center trajectory as a convolution PSF.

    Negate sampling displacement for convolution. Do not recenter away real shift.
    """
    h, w = operator.shape
    center = operator.weights.new_tensor([(w - 1) / 2, (h - 1) / 2, 1])
    points = operator.homographies @ center
    offsets = -(points[:, :2] / points[:, 2:] - center[:2])
    radius = int(offsets.abs().max().ceil()) + 1
    size = 2 * radius + 1
    shifted = offsets + radius
    lower = shifted.floor().long()
    fraction = shifted - lower
    result = operator.weights.new_zeros(size * size)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        coefficient = (fraction[:, 0] if dx else 1 - fraction[:, 0]) * (
            fraction[:, 1] if dy else 1 - fraction[:, 1]
        )
        index = (lower[:, 1] + dy) * size + lower[:, 0] + dx
        result = result.scatter_add(0, index, operator.weights * coefficient)
    kernel = result.reshape(size, size)
    return kernel.sum(1)[:, None] * kernel.sum(0)[None] if separable else kernel


def wiener(observed: Tensor, psf: Tensor, *, strength: float = 0.01) -> Tensor:
    """Circular-boundary identity-Tikhonov inverse, with no clipping or padding claim."""
    if (
        observed.ndim != 3
        or psf.ndim != 2
        or any(n % 2 != 1 for n in psf.shape)
        or any(a > b for a, b in zip(psf.shape, observed.shape[-2:], strict=True))
        or not 0 < strength < float("inf")
        or (psf < 0).any()
        or not torch.allclose(psf.sum(), psf.new_tensor(1))
    ):
        raise ValueError(
            "Wiener requires a normalized odd PSF fitting C x H x W and positive strength"
        )
    canvas = torch.zeros_like(observed[0])
    h, w = psf.shape
    canvas[:h, :w] = psf
    response = torch.fft.fft2(torch.roll(canvas, (-(h // 2), -(w // 2)), (-2, -1)))
    return torch.fft.ifft2(
        torch.fft.fft2(observed) * response.conj() / (response.abs().square() + strength)
    ).real
