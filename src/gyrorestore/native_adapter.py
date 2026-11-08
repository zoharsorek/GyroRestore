"""Image-conditioned PMA residuals in GyroDeblurNet's ordered native field space."""

import torch
from torch import nn
from torch.nn import functional as F

from gyrorestore.kernel_set import KernelSetEncoder


class NativePMA(nn.Module):
    """Pooled tokens are features, never interpreted as unordered trajectory endpoints.

    Each output pair corrects one of the existing eight consecutive displacements.
    Bounds are per component in full-image pixels, independent of field resolution.
    """

    def __init__(self, bound: float = 1.0, detail: bool = False):
        super().__init__()
        if bound <= 0:
            raise ValueError("bound must be positive")
        self.bound = bound
        self.detail = detail
        self.encoder = KernelSetEncoder(dim=16, heads=2, seeds=4, out=32, freqs=8)
        self.image = (
            nn.Sequential(
                nn.Conv2d(3, 8, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 16, 3, stride=2, padding=1),
                nn.GELU(),
            )
            if detail
            else nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU())
        )
        self.residual = nn.Sequential(
            nn.Conv2d(32 + 16 + 16, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 16, 1)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def image_features(self, image, grid):
        if self.detail:
            return F.adaptive_avg_pool2d(self.image(image), grid)
        return self.image(F.adaptive_avg_pool2d(image, grid))

    def forward(self, d, t, mass, image, field, grid):
        tokens = self.encoder(d, t, mass, grid)
        local = self.image_features(image, grid)
        base = F.adaptive_avg_pool2d(field, grid)
        raw = self.residual(torch.cat([tokens, local, base], 1))
        delta = self.bound * torch.tanh(raw)
        return F.interpolate(delta, field.shape[-2:], mode="bilinear", align_corners=False)
