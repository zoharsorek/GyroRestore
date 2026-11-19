"""019 §77w: observation cleaner. It maps the GyroDeblurNet-recipe observation y to the consistent
observation H x (exact gyro), so the physics chain sees what it is good at.

Predicts δ = y − H x (saturation, PG noise, the colour round trip, frame-average vs H x mismatch)
and returns ŷ = y − δ̂ = y + f(features). The backbone is refine.RefineHead's NAFNet U-Net with an
FFT bottleneck, trained from scratch (no GyroDeblurNet weights). The last conv is zero-initialised,
so ŷ = y at init.
Inputs: y (3), saturation indicator (any channel ≥ 0.98) and the operator support. No gyro or H
input: building H per sample cost 0.35 s on CPU (the smoke), and the smeared highlights are
visible in y itself.
"""

import torch
from torch import Tensor, nn

from gyrorestore.refine import SATURATED, RefineHead

CHANNELS = 5


class Cleaner(nn.Module):
    def __init__(self, width: int = 32, encoder=(2, 2, 2, 2), decoder=(1, 1, 1, 1), middle=4):
        super().__init__()
        self.net = RefineHead(width, encoder, decoder, middle, channels=CHANNELS)

    @staticmethod
    def features(y: Tensor, support: Tensor) -> Tensor:
        """C×H×W y, H×W bool support -> 5×H×W."""
        sat = (y >= SATURATED).any(0, keepdim=True).to(y.dtype)
        return torch.cat([y, sat, support[None].to(y.dtype)])

    def forward(self, y: Tensor, feats: Tensor) -> Tensor:
        """N×3×H×W y, N×5×H×W features -> ŷ (N×3×H×W)."""
        return y + self.net.correction(feats)
