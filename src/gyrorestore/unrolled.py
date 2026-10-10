"""M0 (unrolled linearized ADMM with our H) and B4 (the same network without data steps).

Follows DMBSR's linearized ADMM (Laroche et al., WACV 2023) as a first-party
implementation; no DMBSR code is used. One DRUNet prior is shared across iterations.
Per-iteration (tau, rho, sigma) come from a small MLP of log sigma_y as multiplicative
corrections that are exactly 1 at initialisation, so the untrained schedule is DPIR's:
sigma from 49/255 down to sigma_y, rho = 0.23 sigma_y^2 / sigma^2, tau = 1 / (L + rho),
with L estimated per operator by power iteration on H^T M H (column sums of H can exceed 1).
B4 sees the observation y and its extra channels at every iteration.
"""

import math

import torch
from torch import Tensor, nn

from gyrorestore.drunet import DRUNet

START_SIGMA = 49 / 255


class Unrolled(nn.Module):
    def __init__(self, prior: DRUNet, *, iterations: int = 8, extra_channels: int = 0):
        super().__init__()
        if iterations < 2 or extra_channels < 0:
            raise ValueError("require at least two iterations and nonnegative extra channels")
        self.prior, self.iterations = prior, iterations
        if extra_channels:  # B4: widen the head for y + extra; new inputs start at zero
            old = prior.m_head
            head = nn.Conv2d(old.in_channels + 3 + extra_channels, old.out_channels, 3, padding=1,
                             bias=False)  # fmt: skip
            with torch.no_grad():
                head.weight.zero_()
                head.weight[:, : old.in_channels] = old.weight
            prior.m_head = head
        self.extra_channels = extra_channels
        self.mlp = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3 * iterations)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def schedule(self, sigma_y: float, lipschitz: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
        """Per-iteration (tau, rho, sigma); DPIR's schedule times learned corrections."""
        if not math.isfinite(sigma_y) or sigma_y <= 0:
            raise ValueError("sigma_y must be positive and finite")
        floor = max(sigma_y, 1e-3)
        log_y = torch.tensor([[math.log(floor)]], device=self.mlp[0].weight.device)
        tau_c, rho_c, sigma_c = self.mlp(log_y.to(self.mlp[0].weight.dtype)).view(3, -1).exp()
        steps = torch.linspace(0, 1, self.iterations, device=log_y.device, dtype=tau_c.dtype)
        sigma = torch.exp(math.log(START_SIGMA) * (1 - steps) + math.log(floor) * steps) * sigma_c
        rho = 0.23 * floor**2 / sigma.square() * rho_c
        return tau_c / (lipschitz + rho), rho, sigma

    def denoise(self, image: Tensor, sigma: Tensor, y: Tensor, extra: Tensor | None) -> Tensor:
        parts = [image, sigma.expand_as(image[:1])]
        if self.extra_channels:
            parts += [y, extra]
        return self.prior(torch.cat(parts)[None])[0]

    def forward(self, y, sigma_y, *, op=None, mask=None, extra=None):
        """C x H x W input; M0 when `op` (forward/adjoint) and `mask` are given, else B4."""
        if y.ndim != 3 or any(n % 8 for n in y.shape[-2:]):
            raise ValueError("require C x H x W with height and width divisible by 8")
        if (op is None) != (mask is None) or (op is None) == (extra is None):
            raise ValueError("M0 takes op and mask; B4 takes extra")
        if extra is not None and extra.shape != (self.extra_channels, *y.shape[-2:]):
            raise ValueError("extra must have the declared channel count and image size")
        lipschitz = 1.0 if op is None else operator_norm(op, mask)
        tau, rho, sigma = self.schedule(sigma_y, lipschitz)
        x, z, u = y, y, torch.zeros_like(y)
        for k in range(self.iterations):
            if op is None:
                z = self.denoise(z, sigma[k], y, extra)
                continue
            residual = (op.forward(x) - y) * mask
            x = x - tau[k] * (op.adjoint(residual) + rho[k] * (x - z + u))
            z = self.denoise(x + u, sigma[k], y, None)
            u = u + x - z
        return z


@torch.no_grad()
def operator_norm(op, mask, iterations: int = 10) -> float:
    """Largest eigenvalue of H^T M H by power iteration (seeded), with a 1 % margin."""
    generator = torch.Generator().manual_seed(0)
    v = torch.rand(mask.shape, generator=generator, dtype=torch.float64).to(op.weights)
    for _ in range(iterations):
        w = op.adjoint(op.forward(v) * mask)
        value = float(w.norm() / v.norm())
        v = w / w.norm()
    return 1.01 * value
