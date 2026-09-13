"""Parameter-only HQS: differentiable data solves with frozen published image priors."""

import math

import torch
from torch import nn

from gyrorestore.pnp import schedule
from gyrorestore.solver import conjugate_gradient


class PenaltyHQS(nn.Module):
    """Learn bounded stage penalties, preserving derivatives through frozen CNN inputs."""

    def __init__(self, denoisers, *, noise_sigma=0.01, cg_steps=100, rtol=1e-5):
        super().__init__()
        if not len(denoisers) or cg_steps < 1 or not math.isfinite(rtol) or rtol <= 0:
            raise ValueError("require denoisers and positive CG budget")
        self.denoisers = nn.ModuleList(denoisers).eval().requires_grad_(False)
        rhos, _ = schedule(noise_sigma, stages=len(denoisers))
        self.register_buffer("base_rhos", torch.from_numpy(rhos))
        self.theta = nn.Parameter(torch.zeros(len(denoisers)))
        self.cg_steps = cg_steps
        self.rtol = rtol

    def multipliers(self):
        return torch.exp(math.log(4) * torch.tanh(self.theta))

    def forward(self, observed, operator, *, mask=None, diagnostics=False, multiplier=None):
        """An explicit shared multiplier is a fixed control, never a learned parameter."""
        valid = operator.mask[None] if mask is None else mask
        if (
            observed.shape != (1, *operator.shape)
            or not observed.isfinite().all()
            or valid.shape != observed.shape
            or valid.dtype != torch.bool
            or not valid.any()
        ):
            raise ValueError("require finite grayscale input and a nonempty matching boolean mask")
        if multiplier is not None and (not math.isfinite(multiplier) or multiplier <= 0):
            raise ValueError("control multiplier must be positive and finite")
        scales = (
            self.multipliers() if multiplier is None else torch.full_like(self.theta, multiplier)
        )
        rhs = operator.adjoint(observed * valid)
        image, records = observed, []
        for rho, denoiser in zip(self.base_rhos * scales, self.denoisers, strict=True):
            solve = conjugate_gradient(
                lambda x, rho=rho: operator.adjoint(operator.forward(x) * valid) + rho * x,
                rhs + rho * image,
                initial=image,
                steps=self.cg_steps,
                rtol=self.rtol,
            )
            if not solve.converged:
                raise RuntimeError("HQS data solve did not converge within the fixed budget")
            image = denoiser(solve.image[None])[0]
            if image.shape != observed.shape or not image.isfinite().all():
                raise RuntimeError("denoiser output must be finite and preserve the image shape")
            records.append({k: v for k, v in vars(solve).items() if k != "image"})
        return (image, records) if diagnostics else image
