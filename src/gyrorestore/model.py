"""A small independently written prior inside explicit HQS data updates."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore.operator import MotionBlur
from gyrorestore.solver import data_step
from gyrorestore.uncertainty import LowRankNoise


class UnrolledRestorer(nn.Module):
    """Shared residual prior; positive stage penalties; observed-image initialization.

    The same operator and fixed covariance are used at every stage. The caller can
    estimate covariance at a pilot reconstruction before calling this module. This
    first implementation deliberately omits hidden external weights and refinements.
    """

    def __init__(
        self,
        *,
        channels: int = 1,
        width: int = 16,
        stages: int = 3,
        cg_steps: int = 8,
        initial_beta: float = 100.0,
    ):
        super().__init__()
        if min(channels, width, stages, cg_steps) < 1 or not 0 < initial_beta < 1e6:
            raise ValueError("dimensions, stages, solve steps, and beta must be positive")
        self.channels, self.stages, self.cg_steps = channels, stages, cg_steps
        # Current image, measurement, scaled backprojection, and physical blur magnitude.
        self.prior = nn.Sequential(
            nn.Conv2d(3 * channels + 1, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, channels, 3, padding=1),
        )
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.zeros_(self.prior[-1].bias)
        inverse_softplus = initial_beta + math.log(-math.expm1(-initial_beta))
        self.raw_beta = nn.Parameter(torch.full((stages,), inverse_softplus))

    def forward(self, observed: Tensor, operator: MotionBlur, noise: LowRankNoise) -> Tensor:
        if observed.ndim != 3 or observed.shape[0] != self.channels:
            raise ValueError("observed image has the wrong channel count or rank")
        x = observed
        magnitude = operator.blur_magnitude().detach()[None] / max(operator.shape)
        for index in range(self.stages):
            beta = F.softplus(self.raw_beta[index]) + 1e-6
            backprojection = operator.adjoint(noise.apply(operator.forward(x) - observed))
            features = torch.cat((x, observed, backprojection / beta, magnitude), dim=0)
            prior = x + self.prior(features[None])[0]
            x = data_step(
                operator, observed, prior, beta, noise, steps=self.cg_steps, rtol=1e-5
            ).image
        return x
