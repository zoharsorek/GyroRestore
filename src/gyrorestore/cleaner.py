"""019 §77w: observation cleaner. It maps the GyroDeblurNet-recipe observation y to the consistent
observation H x (exact gyro), so the physics chain sees what it is good at.

Predicts δ = y − H x (saturation, PG noise, the colour round trip, frame-average vs H x mismatch)
and returns ŷ = y − δ̂ = y + f(features). The backbone is refine.RefineHead's NAFNet U-Net with an
FFT bottleneck, trained from scratch (no GyroDeblurNet weights). The last conv is zero-initialised,
so ŷ = y at init.
Inputs: y (3), saturation indicator (any channel ≥ 0.98), the operator support and GyroDeblurNet's
16-channel gyro field of H (s71_phase0.gdn_field, half resolution, nearest-upsampled ×2). The field
is needed (auditor): inside the support the target is H x while y comes from the dataset's
avg_blur, so δ holds the avg_blur vs H x mismatch, which is not inferable from y alone.
"""

import torch
from torch import Tensor, nn

from gyrorestore.refine import SATURATED, RefineHead

CHANNELS = 21


class Cleaner(nn.Module):
    def __init__(self, width: int = 32, encoder=(2, 2, 2, 2), decoder=(1, 1, 1, 1), middle=4):
        super().__init__()
        self.net = RefineHead(width, encoder, decoder, middle, channels=CHANNELS)

    @staticmethod
    def features(y: Tensor, support: Tensor, field: Tensor) -> Tensor:
        """C×H×W y, H×W bool support, 16×H/2×W/2 gyro field -> 21×H×W."""
        sat = (y >= SATURATED).any(0, keepdim=True).to(y.dtype)
        up = field.to(y.dtype).repeat_interleave(2, -2).repeat_interleave(2, -1)
        return torch.cat([y, sat, support[None].to(y.dtype), up[..., : y.shape[-2], : y.shape[-1]]])

    def forward(self, y: Tensor, feats: Tensor) -> Tensor:
        """N×3×H×W y, N×21×H×W features -> ŷ (N×3×H×W)."""
        return y + self.net.correction(feats)
