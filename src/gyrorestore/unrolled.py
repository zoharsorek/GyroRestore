"""M0 (unrolled HQS with truncated-CG data solves on our H) and B4 (no data step).

M0 is DPIR's half-quadratic splitting made trainable: each of the 8 iterations solves
(H^T M H + rho I) x = H^T M y + rho z by a fixed number of conjugate-gradient steps,
warm-started and differentiated through (solver.conjugate_gradient), then denoises with
one DRUNet shared across iterations. Per-iteration (rho, sigma) are MLP(log sigma_y)
corrections that are exactly 1 at initialisation, so the untrained schedule is DPIR's:
sigma from 49/255 down to sigma_y and rho = 0.23 sigma_y^2 / sigma^2.
B4 runs the same network with the data solves removed; it sees the observation y and its
extra channels at every iteration through zero-initialised head channels.
"""

import copy
import math

import torch
from torch import Tensor, nn

from gyrorestore.drunet import DRUNet
from gyrorestore.solver import conjugate_gradient

START_SIGMA = 49 / 255
DISPLACEMENT_SCALE = 64.0  # pixels; fixed B4 input normalisation (002 Amendment 2 part 4)


class Unrolled(nn.Module):
    def __init__(
        self, prior: DRUNet, *, iterations: int = 8, cg_steps: int = 20, extra_channels: int = 0
    ):
        super().__init__()
        if iterations < 2 or cg_steps < 1 or extra_channels < 0:
            raise ValueError("require >= 2 iterations, >= 1 CG step, nonnegative extra channels")
        prior = copy.deepcopy(prior)  # B4 widens the head; never mutate the caller's DRUNet
        self.prior, self.iterations, self.cg_steps = prior, iterations, cg_steps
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

    def denoise(self, image: Tensor, sigma: Tensor, y: Tensor, extra: Tensor | None) -> Tensor:
        parts = [image, sigma.expand_as(image[:1])]
        if self.extra_channels:
            parts += [y, extra]
        return self.prior(torch.cat(parts)[None])[0]

    def forward(self, y, sigma_y, *, op=None, mask=None, extra=None):
        """C x H x W input; M0 when `op` (forward/adjoint) and `mask` are given, else B4.

        Returns the output and the M0 solves' convergence flags (empty for B4).
        """
        if y.ndim != 3 or any(n % 8 for n in y.shape[-2:]):
            raise ValueError("require C x H x W with height and width divisible by 8")
        if (op is None) != (mask is None) or (op is None) == (extra is None):
            raise ValueError("M0 takes op and mask; B4 takes extra")
        if extra is not None and extra.shape != (self.extra_channels, *y.shape[-2:]):
            raise ValueError("extra must have the declared channel count and image size")
        rho, sigma = self.schedule(sigma_y)
        z, converged = y, []
        rhs_data = None if op is None else op.adjoint(y * mask)
        for k in range(self.iterations):
            if op is None:
                z = self.denoise(z, sigma[k], y, extra)
                continue
            solve = conjugate_gradient(
                lambda v, r=rho[k]: op.adjoint(op.forward(v) * mask) + r * v,
                rhs_data + rho[k] * z, initial=z, steps=self.cg_steps, rtol=1e-5,
            )  # fmt: skip
            converged.append(solve.converged)
            z = self.denoise(solve.image, sigma[k], y, None)
        return z, converged


def displacement_field(homographies: Tensor, shape: tuple[int, int]) -> Tensor:
    """B4's motion input: (H_j(p) - p) / 64 px for each pose, as (dx, dy) channel pairs.

    Homographies map observation pixels into the reference image (as in MotionBlur).
    Pixels whose mapped point leaves the image, or lies behind the camera, are zero.
    Computed on the full image; training crops slice it (002 Amendment 2 part 4, E2).
    """
    if homographies.ndim != 3 or homographies.shape[1:] != (3, 3) or len(shape) != 2:
        raise ValueError("require Q x 3 x 3 homographies and an H x W shape")
    h, w = shape
    y, x = torch.meshgrid(
        torch.arange(h, dtype=homographies.dtype, device=homographies.device),
        torch.arange(w, dtype=homographies.dtype, device=homographies.device),
        indexing="ij",
    )
    points = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    channels = []
    for pose in homographies:
        mapped = pose @ points
        front = mapped[2] > 1e-8
        u = mapped[0] / torch.where(front, mapped[2], torch.ones_like(mapped[2]))
        v = mapped[1] / torch.where(front, mapped[2], torch.ones_like(mapped[2]))
        inside = front & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        channels += [torch.where(inside, u - points[0], 0), torch.where(inside, v - points[1], 0)]
    return (torch.stack(channels) / DISPLACEMENT_SCALE).reshape(-1, h, w)
