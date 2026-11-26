"""Calibrated low-rank observation covariance, with an exact diagonal control."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


class LowRankNoise:
    """Apply (diag(variance) + U U^T)^-1 on a fixed observation support.

    Modes have shape rank x *image_shape. Masked pixels do not contribute to the
    likelihood, determinant, or solve. Only the small rank x rank matrix is factored.
    """

    def __init__(
        self, variance: Tensor, modes: Tensor | None = None, *, mask: Tensor | None = None
    ):
        if (
            not variance.is_floating_point()
            or not variance.isfinite().all()
            or (variance <= 0).any()
        ):
            raise ValueError("variance must be finite and strictly positive")
        modes = variance.new_empty((0, *variance.shape)) if modes is None else modes
        if modes.shape[1:] != variance.shape or modes.ndim != variance.ndim + 1:
            raise ValueError("modes must have shape rank x *variance.shape")
        if (
            modes.dtype != variance.dtype
            or modes.device != variance.device
            or not modes.isfinite().all()
        ):
            raise ValueError("modes must be finite and match variance dtype/device")
        mask = torch.ones_like(variance, dtype=torch.bool) if mask is None else mask
        if (
            mask.shape != variance.shape
            or mask.dtype != torch.bool
            or mask.device != variance.device
        ):
            raise ValueError("mask must be boolean and match variance shape/device")
        if not mask.any():
            raise ValueError("at least one observation is required")
        self.variance, self.modes, self.mask = variance, modes, mask.detach().clone()
        self._d = variance[self.mask]
        self._u = modes.reshape(len(modes), variance.numel())[:, self.mask.flatten()].T
        self._weighted_u = self._u / self._d[:, None]
        gram = torch.eye(len(modes), dtype=variance.dtype, device=variance.device)
        self._chol = (
            torch.linalg.cholesky(gram + self._u.T @ self._weighted_u) if len(modes) else None
        )

    def apply(self, residual: Tensor) -> Tensor:
        if residual.shape != self.variance.shape or residual.dtype != self.variance.dtype:
            raise ValueError("residual must match variance shape and dtype")
        weighted = residual[self.mask] / self._d
        result = weighted
        if self._chol is not None:
            # Native triangular solves support MPS and retain covariance gradients.
            rhs = (self._u.T @ weighted)[:, None]
            first = torch.linalg.solve_triangular(self._chol, rhs, upper=False)
            correction = torch.linalg.solve_triangular(self._chol.T, first, upper=True)[:, 0]
            result = weighted - self._weighted_u @ correction
        return torch.zeros_like(residual).masked_scatter(self.mask, result)

    def logdet(self) -> Tensor:
        correction = 0 if self._chol is None else 2 * self._chol.diag().log().sum()
        return self._d.log().sum() + correction

    def nll(self, residual: Tensor) -> Tensor:
        """Normalized Gaussian negative log likelihood on valid observations."""
        return 0.5 * (
            (residual * self.apply(residual)).sum()
            + self.logdet()
            + self._d.numel() * math.log(2 * math.pi)
        )

    def diagonal(self) -> "LowRankNoise":
        """Retain the same marginal variances while removing cross-pixel covariance."""
        return LowRankNoise(self.variance + self.modes.square().sum(0), mask=self.mask)


def parameter_modes(render: Callable[[Tensor], Tensor], mean: Tensor, covariance: Tensor) -> Tensor:
    """Return J L as rank-first image modes using one JVP per nuisance direction.

    These modes are detached for a frozen-covariance restoration step. This does not
    differentiate the full image-dependent marginal likelihood through its covariance.
    """
    if mean.ndim != 1 or covariance.shape != (mean.numel(), mean.numel()):
        raise ValueError("expected a vector mean and matching square covariance")
    if (
        not mean.is_floating_point()
        or covariance.dtype != mean.dtype
        or covariance.device != mean.device
    ):
        raise ValueError("mean and covariance must share floating dtype/device")
    if not mean.isfinite().all() or not covariance.isfinite().all():
        raise ValueError("mean and covariance must be finite")
    if not torch.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-6):
        raise ValueError("covariance must be symmetric")
    values, vectors = torch.linalg.eigh(covariance.detach())
    if (values < -1e-10).any() or mean.numel() == 0:
        raise ValueError("covariance must be positive semidefinite and nonempty")
    factor = vectors * values.clamp_min(0).sqrt()
    return torch.stack(
        [
            torch.autograd.functional.jvp(render, mean, direction, create_graph=False)[1]
            for direction in factor.T
        ]
    ).detach()
