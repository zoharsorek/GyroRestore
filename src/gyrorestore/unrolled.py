"""M0: unrolled HQS with truncated-CG data solves on our H.

M0 is DPIR's half-quadratic splitting made trainable: each of the 8 iterations solves
(H^T M H + rho I) x = H^T M y + rho z by a fixed number of conjugate-gradient steps,
warm-started and differentiated through (solver.conjugate_gradient), then denoises with
one DRUNet shared across iterations. Per-iteration (rho, sigma) are MLP(log sigma_y)
corrections that are exactly 1 at initialisation, so the untrained schedule is DPIR's:
sigma from 49/255 down to sigma_y and rho = 0.23 sigma_y^2 / sigma^2.
"""

import math

import torch
from torch import Tensor, nn

from gyrorestore.drunet import DRUNet
from gyrorestore.solver import conjugate_gradient

START_SIGMA = 49 / 255


class Unrolled(nn.Module):
    def __init__(self, prior: DRUNet, *, iterations: int = 8, cg_steps: int = 20):
        super().__init__()
        if iterations < 2 or cg_steps < 1:
            raise ValueError("require at least two iterations and one CG step")
        self.prior, self.iterations, self.cg_steps = prior, iterations, cg_steps
        self.mlp = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2 * iterations)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def schedule(self, sigma_y: float) -> tuple[Tensor, Tensor]:
        """Per-iteration (rho, sigma): DPIR's schedule times learned corrections."""
        if not math.isfinite(sigma_y) or sigma_y <= 0:
            raise ValueError("sigma_y must be positive and finite")
        floor = max(sigma_y, 1e-3)
        weight = self.mlp[0].weight
        log_y = torch.tensor([[math.log(floor)]], device=weight.device, dtype=weight.dtype)
        rho_c, sigma_c = self.mlp(log_y).view(2, -1).exp()
        steps = torch.linspace(0, 1, self.iterations, device=weight.device, dtype=weight.dtype)
        sigma = torch.exp(math.log(START_SIGMA) * (1 - steps) + math.log(floor) * steps) * sigma_c
        return 0.23 * floor**2 / sigma.square() * rho_c, sigma

    def denoise(self, image: Tensor, sigma: Tensor) -> Tensor:
        return self.prior(torch.cat([image, sigma.expand_as(image[:1])])[None])[0]

    def forward(self, y: Tensor, sigma_y: float, op, mask: Tensor) -> tuple[Tensor, list[bool]]:
        """C x H x W input; returns the output and every solve's convergence flag."""
        if y.ndim != 3 or any(n % 8 for n in y.shape[-2:]):
            raise ValueError("require C x H x W with height and width divisible by 8")
        rho, sigma = self.schedule(sigma_y)
        z, converged = y, []
        rhs_data = op.adjoint(y * mask)
        for k in range(self.iterations):
            solve = conjugate_gradient(
                lambda v, r=rho[k]: op.adjoint(op.forward(v) * mask) + r * v,
                rhs_data + rho[k] * z, initial=z, steps=self.cg_steps, rtol=1e-5, check=False,
            )  # fmt: skip
            converged.append(solve.converged)
            z = self.denoise(solve.image, sigma[k])
        return z, converged
