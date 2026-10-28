"""DPIR's fixed DRUNet architecture and a checked inference adapter.

Adapted from cszn/DPIR@15bca3fcc1f3cc51a1f99ccf027691e278c19354,
models/network_unet.py (UNetRes) and models/basicblock.py (ResBlock).
Copyright (c) 2020 Kai Zhang. MIT; see THIRD_PARTY_NOTICES/DPIR.txt.
Only the released stride-convolution/transposed-convolution configuration is retained.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from gyrorestore.intake import sha256

GRAY_CHECKPOINT_SHA256 = "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4"
COLOR_CHECKPOINT_SHA256 = "479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4"


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.res(x)


class DRUNet(nn.Module):
    """Checkpoint-compatible UNetRes; smaller widths are for numerical fixtures only."""

    def __init__(self, channels=1, widths=(64, 128, 256, 512), blocks=4):
        super().__init__()
        if channels not in (1, 3) or len(widths) != 4 or min(widths) < 1 or blocks < 2:
            raise ValueError("require 1/3 channels, four positive widths and at least two blocks")
        self.m_head = nn.Conv2d(channels + 1, widths[0], 3, padding=1, bias=False)
        for i in range(3):
            low, high = widths[i : i + 2]
            setattr(
                self,
                f"m_down{i + 1}",
                nn.Sequential(
                    *[_Residual(low) for _ in range(blocks)],
                    nn.Conv2d(low, high, 2, stride=2, bias=False),
                ),
            )
            setattr(
                self,
                f"m_up{i + 1}",
                nn.Sequential(
                    nn.ConvTranspose2d(high, low, 2, stride=2, bias=False),
                    *[_Residual(low) for _ in range(blocks)],
                ),
            )
        self.m_body = nn.Sequential(*[_Residual(widths[3]) for _ in range(blocks)])
        self.m_tail = nn.Conv2d(widths[0], channels, 3, padding=1, bias=False)

    def forward(self, x):
        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        return self.m_tail(x + x1)


def load_drunet(checkpoint, *, expected_sha256, channels=1, device="cpu"):
    """Load only an explicitly identified state dictionary; never download implicitly."""
    if sha256(checkpoint) != expected_sha256:
        raise ValueError("DRUNet checkpoint checksum mismatch")
    model = DRUNet(channels)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval().requires_grad_(False).to(device)


@torch.no_grad()
def denoise(model, image, sigma):
    """Denoise C×H×W with normalized sigma; pad right/bottom to eight, then crop.

    No clipping, tiling or test-time augmentation. Padding is a declared adaptation
    of upstream inference, not a reproduction of its recursive tile/augmentation path.
    """
    if (
        image.ndim != 3
        or image.shape[0] != model.m_tail.out_channels
        or min(image.shape) < 1
        or not image.is_floating_point()
        or not image.isfinite().all()
        or not math.isfinite(sigma)
        or sigma < 0
    ):
        raise ValueError("require finite C×H×W image and nonnegative normalized sigma")
    parameter = next(model.parameters())
    if image.dtype != parameter.dtype or image.device != parameter.device:
        raise ValueError("image must match DRUNet dtype and device")
    height, width = image.shape[-2:]
    padded = F.pad(image[None], (0, -width % 8, 0, -height % 8), mode="replicate")
    noise = torch.full_like(padded[:, :1], sigma)
    return model(torch.cat((padded, noise), dim=1))[0, :, :height, :width]


GAMMA = 2.2
GAMMA_EPS = 1e-3  # 019 §20: clamp before z ** (1 / 2.2); the Jacobian is finite there
GAMMA_SIGMA_CAP = 50 / 255  # 019 §20: DRUNet's training range


def gamma_denoise(model, image, sigma, *, sigma_map, passthrough=None):
    """019 §20: denoise linear-light C×H×W in display gamma, where DRUNet was trained.

    u = z^(1/2.2), D(u, σ_u), back to linear. σ_u = σ · (1/2.2) · z^(1/2.2 − 1) (channel mean of
    z, clamped ≥ GAMMA_EPS, capped at GAMMA_SIGMA_CAP): per pixel if `sigma_map`, else its mean.
    019 §22 `passthrough`: the denoiser sees z clamped to [GAMMA_EPS, 1] and the out-of-range part
    is added back unchanged: "high" adds back only z − 1 above 1, "both" adds back z − clamp(z).
    σ_u is computed as without it, so only the image input changes.
    """
    z = image.clamp(min=GAMMA_EPS)
    jac = sigma / GAMMA * z.mean(0, keepdim=True) ** (1 / GAMMA - 1)
    sigma_u = jac.clamp(max=GAMMA_SIGMA_CAP)
    if not sigma_map:
        sigma_u = torch.full_like(sigma_u, float(sigma_u.mean()))
    if passthrough is not None:
        z = image.clamp(GAMMA_EPS, 1)
        rest = (image - z) if passthrough == "both" else (image - 1).clamp(min=0)
    height, width = image.shape[-2:]
    pad = (0, -width % 8, 0, -height % 8)
    u = F.pad((z ** (1 / GAMMA))[None], pad, mode="replicate")
    s = F.pad(sigma_u[None], pad, mode="replicate")
    out = model(torch.cat((u, s), dim=1))[0, :, :height, :width].clamp(min=0) ** GAMMA
    return out if passthrough is None else out + rest


def sigma_u_quantiles(z: torch.Tensor, q: int = 256) -> torch.Tensor:
    """019 §32: `q` mid-point quantiles of gamma_denoise's per-pixel Jacobian factor
    m = clamp(z, GAMMA_EPS).mean(0) ** (1/2.2 - 1), so the scalar σ_u can be re-evaluated (and
    differentiated) at any σ without the frame: see sigma_u_from_quantiles.

    z: the C×H×W linear image gamma_denoise would see (e.g. a 1-stage CG solve).
    q: number of quantiles.
    Returns: float32 tensor of `q` quantiles of m.
    """
    m = z.clamp(min=GAMMA_EPS).mean(0) ** (1 / GAMMA - 1)
    probs = (torch.arange(q, dtype=torch.float64) + 0.5) / q
    return torch.quantile(m.flatten().double(), probs.to(m.device)).float()


def sigma_u_from_quantiles(quantiles: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """gamma_denoise's sigma_map=False σ_u at σ from stored quantiles: mean(clamp(σ/γ·m, cap)).

    quantiles: (..., Q) from sigma_u_quantiles.
    sigma: (...) unit-range denoiser σ; differentiable.
    Returns: (...) σ_u.
    """
    jac = sigma[..., None] / GAMMA * quantiles
    return jac.clamp(max=GAMMA_SIGMA_CAP).mean(-1)
