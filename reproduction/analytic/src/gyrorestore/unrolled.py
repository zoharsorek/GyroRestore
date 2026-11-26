"""M0: unrolled HQS with truncated-CG data solves on our H.

M0 is DPIR's half-quadratic splitting made trainable: each of the 8 iterations solves
(H^T M H + rho I) x = H^T M y + rho z by a fixed number of conjugate-gradient steps,
warm-started and differentiated through (solver.conjugate_gradient), then denoises with
one DRUNet shared across iterations. Per-iteration (rho, sigma) are MLP(log sigma_y)
corrections that are exactly 1 at initialisation, so the untrained schedule is DPIR's:
sigma from 49/255 down to sigma_y and rho = 0.23 sigma_y^2 / sigma^2.

Protocol 018 options: `floor` (the base schedule ends at max(sigma_y, floor), floor3 =
7.65/255), `features` (context inputs, clipped to the buffers lo/hi recorded from the
training inputs), `bound` (each correction factor in [1/bound, bound] by tanh scaling)
and `amp` (bfloat16 autocast on the prior only, CUDA).
"""

import math

import torch
from torch import Tensor, nn

from gyrorestore.drunet import GAMMA, GAMMA_EPS, GAMMA_SIGMA_CAP, DRUNet
from gyrorestore.solver import conjugate_gradient

START_SIGMA = 49 / 255
W_FLOOR = 0.05  # 019 §77r: robust data weight floor (auditor: the data term can never be dropped)


def gamma_prior(prior: DRUNet, image: Tensor, sigma: Tensor) -> Tensor:
    """drunet.gamma_denoise(sigma_map=False) with σ kept a tensor, so σ's learned correction
    gets a gradient; same value as gamma_denoise for the same inputs."""
    z = image.clamp(min=GAMMA_EPS)
    sigma_u = (sigma / GAMMA * z.mean(0, keepdim=True) ** (1 / GAMMA - 1)).clamp(
        max=GAMMA_SIGMA_CAP
    )
    stacked = torch.cat([z ** (1 / GAMMA), sigma_u.mean().expand_as(z[:1])])[None]
    return prior(stacked)[0].clamp(min=0) ** GAMMA


class RobustHead(nn.Module):
    """019 §77r per-image head: (a, log k) from y (display gamma) and the data mask.

    a scales the image's σ (σ_img = σ_y · e^a, |a| ≤ log 4); k sets the robust scale c = k σ_img of
    the per-pixel data weight w = max(1 / (1 + r²/c²), W_FLOOR), r² the stage residual. One degree
    of freedom per image each (auditor: no free per-pixel w). c = k σ, not a free c, so the c·σ²
    valley that collapsed §32's predictor is not reachable. At initialisation a = 0 and k = K0.
    """

    K0, K_RANGE, A_BOUND = 30.0, (1.0, 100.0), math.log(4)

    def __init__(self, width: int = 16):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
        )  # fmt: skip
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        lo, hi = (math.log(v) for v in self.K_RANGE)
        self.lo, self.span = lo, hi - lo
        self.offset = math.log((math.log(self.K0) - lo) / (hi - math.log(self.K0)))  # logit

    def forward(self, y: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        m = mask[:1]
        u = y.clamp(min=0) ** (1 / 2.2)
        f = self.convs(torch.cat([u * m, m])[None])
        pooled = f.mean((-2, -1))[0]
        a_raw, k_raw = self.out(pooled)
        a = self.A_BOUND * torch.tanh(a_raw)
        log_k = self.lo + self.span * torch.sigmoid(k_raw + self.offset)
        return a, log_k


class Unrolled(nn.Module):
    def __init__(
        self,
        prior: DRUNet,
        *,
        iterations: int = 8,
        cg_steps: int = 20,
        features: int = 1,
        floor: float = 0.0,
        bound: float | None = None,
        amp: bool = False,
        rtol: float = 1e-5,
        head: nn.Module | None = None,
        refiner: nn.Module | None = None,
        gamma: bool = False,
        robust_head: nn.Module | None = None,
    ):
        super().__init__()
        if iterations < 2 or cg_steps < 1:
            raise ValueError("require at least two iterations and one CG step")
        if bound is not None and bound <= 1:
            raise ValueError("bound must exceed 1")
        self.prior, self.iterations, self.cg_steps = prior, iterations, cg_steps
        self.head = head  # 019 §13 refinement head; None keeps the 018 model and its state dict
        self.refiner = refiner  # 019 §16: x_K-only refiner, z = refiner(z) after the iterations
        self.floor, self.bound, self.amp, self.rtol = floor, bound, amp, rtol
        self.gamma = gamma  # 019 §77p: denoise in display gamma, as current8's gamma_denoise
        self.early_stop = False  # True: each solve stops at rtol (inference only, no grad)
        self.robust_head = robust_head  # 019 §77r; None keeps the §77p model and its state dict
        self.stats: dict[str, float] = {}
        self.register_buffer("lo", torch.full((features,), -math.inf))
        self.register_buffer("hi", torch.full((features,), math.inf))
        self.mlp = nn.Sequential(
            nn.Linear(features, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2 * iterations),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def schedule(self, sigma_y: float, context=None) -> tuple[Tensor, Tensor]:
        """Per-iteration (rho, sigma): DPIR's schedule on max(sigma_y, floor) times learned
        corrections; `context` defaults to [log of that base]."""
        if not math.isfinite(sigma_y) or sigma_y <= 0:
            raise ValueError("sigma_y must be positive and finite")
        base = max(sigma_y, self.floor, 1e-3)
        weight = self.mlp[0].weight
        features = [math.log(base)] if context is None else context
        x = torch.as_tensor(features, device=weight.device, dtype=weight.dtype)
        x = torch.clamp(x, self.lo.to(x), self.hi.to(x))[None]
        raw = self.mlp(x).view(2, -1)
        if self.bound is not None:
            raw = math.log(self.bound) * torch.tanh(raw)
        rho_c, sigma_c = raw.exp()
        steps = torch.linspace(0, 1, self.iterations, device=weight.device, dtype=weight.dtype)
        sigma = torch.exp(math.log(START_SIGMA) * (1 - steps) + math.log(base) * steps) * sigma_c
        return 0.23 * base**2 / sigma.square() * rho_c, sigma

    def denoise(self, image: Tensor, sigma: Tensor) -> Tensor:
        if self.gamma:
            return gamma_prior(self.prior, image, sigma)
        stacked = torch.cat([image, sigma.expand_as(image[:1])])[None]
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp and image.is_cuda):
            out = self.prior(stacked)[0]
        return out.to(image.dtype)

    def forward(
        self, y: Tensor, sigma_y: float, op, mask: Tensor, context=None
    ) -> tuple[Tensor, list[bool]]:
        """C x H x W input; returns the output and every solve's convergence flag."""
        if y.ndim != 3 or any(n % 8 for n in y.shape[-2:]):
            raise ValueError("require C x H x W with height and width divisible by 8")
        rho, sigma = self.schedule(sigma_y, context)
        c = None
        if self.robust_head is not None:
            # σ_img = σ_y e^a: the DPIR schedule on base σ_img, as tensors (σ_k ∝ base^t,
            # ρ_k ∝ base^2(1 − t)), so a gets a gradient; c = k σ_img in y's units
            a, log_k = self.robust_head(y, mask)
            t = torch.linspace(0, 1, self.iterations, device=rho.device, dtype=rho.dtype)
            sigma, rho = sigma * torch.exp(a * t), rho * torch.exp(2 * a * (1 - t))
            c = torch.exp(log_k + a) * max(sigma_y, self.floor, 1e-3)
            self.stats = {"sigma_factor": float(torch.exp(a)), "k": float(torch.exp(log_k))}
        z, converged = y, []
        weight, rhs_data = mask, op.adjoint(y * mask)
        lows, means = [], []
        for k in range(self.iterations):
            if c is not None and k > 0:  # IRLS from the second stage; r² of the current iterate
                r2 = (op.forward(z.detach()) - y).square().mean(0, keepdim=True)
                weight = mask * (1 / (1 + r2 / c.square())).clamp(min=W_FLOOR)
                rhs_data = op.adjoint(y * weight)
                inside = mask[:1] > 0
                means.append(float(weight[:1][inside].mean()))
                lows.append(float((weight[:1][inside] < 0.2).float().mean()))
            # clone: on MPS the 0-d view rho[k] (k ≥ 1) gave wrong CG solves at 384² with the
            # cached MotionBlur (019 §77p, 16 Nov: init 11.1 dB vs current8 21.6; CPU exact)
            r, s = rho[k].clone(), sigma[k].clone()
            solve = conjugate_gradient(
                lambda v, r=r, m=weight: op.adjoint(op.forward(v) * m) + r * v,
                rhs_data + r * z, initial=z, steps=self.cg_steps, rtol=self.rtol,
                check=self.early_stop,
            )  # fmt: skip
            converged.append(solve.converged)
            z = self.denoise(solve.image, s)
        if means:
            self.stats |= {"w_mean": sum(means) / len(means), "w_below_0.2": lows[-1]}
        if self.head is not None:
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp and y.is_cuda):
                refined = self.head(z, y, op, op.mask)  # valid operator mask, no sat_mask
            z = refined.to(y.dtype)
        if self.refiner is not None:
            z = self.refiner(z)
        return z, converged
