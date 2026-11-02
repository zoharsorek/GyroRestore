"""Lift one continuous scalar into a vector a linear readout can localize on."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class GaussianFourierFeatures(nn.Module):
    """Fixed Gaussian Fourier features for one continuous scalar.

    Named for the draw: the frequencies come from a Gaussian, which distinguishes this from the
    deterministic sinusoidal ladders elsewhere in the tree that also go by "Fourier features".

    A single scalar into a linear layer buys only a ramp, so a network fitting detail at one
    coordinate has to compose it through depth. Projecting onto random sinusoids first gives
    localized features immediately. The frequencies are drawn once from a seed and never
    trained, so ``seed`` and ``scale`` are part of what an embedding means.
    """

    frequencies: Tensor

    def __init__(self, *, num_features: int, scale: float, seed: int) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        frequencies = torch.randn(num_features, generator=generator) * scale
        self.register_buffer("frequencies", frequencies)

    @property
    def width(self) -> int:
        """Feature count this module emits per scalar."""
        return 2 * int(self.frequencies.shape[0])

    def forward(self, *, value: Tensor) -> Tensor:
        """Map scalars ``(...)`` to features ``(..., 2 * num_features)``."""
        projected = 2.0 * math.pi * value.unsqueeze(-1) * self.frequencies
        return torch.cat((projected.sin(), projected.cos()), dim=-1)


__all__ = ["GaussianFourierFeatures"]
