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
        """Learned per-stage penalty scales, bounded to (1/4, 4) by construction.

        tanh saturates, so no value of theta escapes that box -- measured across theta
        in [-8, 8] the range is 0.2500 to 4.0000. The bound is deliberate for the
        fixture-scale work this parameterisation was trained on, and it is a hard
        structural limit on real GyroBlur data.

        Measured: at the re-derived noise level the achieved residual sits 4x to 9x
        BELOW sigma across this whole box. Log-interpolating the swept table between its
        bracketing points -- multiplier 64 at ratio 0.861 and 256 at 1.229 -- puts the
        ratio-1.0 crossing near multiplier 115. The box is therefore short of it by
        about 29x, and training cannot close that; no theta reaches it. (An earlier note
        said 500 and 125x, extrapolated from the superseded narrow grid before the wide
        sweep measured the crossing directly.)

        Re-deriving sigma does not rescue it. `pnp.schedule` ends its ladder at
        0.23 * sigma^2 / sigma^2 = 0.23 for EVERY sigma, so the final-stage rho is
        unchanged and only the data weight 1/sigma^2 moves -- a 6.3x shift from 0.01 to
        0.02519, which is already inside the measured ratios above.

        Scope: this is a property of PenaltyHQS and the plug-and-play IRCNN/DPIR line,
        including the eight-scalar parameterisation Protocol 007 trained. It does NOT
        affect `model.UnrolledRestorer`, whose beta is a softplus and unbounded above,
        so the arm carrying Protocol 002's primary hypothesis is unconstrained here.
        Protocol 007's negative result stands on its own terms -- it ran on fixtures
        where sigma was approximately right and the optimum near multiplier 1 -- but
        reusing this parameterisation for GyroBlur work would search a range that
        cannot contain the answer.
        """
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
