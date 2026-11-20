"""019 §77ab: penalised RL + a learned residual + the frozen pretrained DRUNet, per DPIR stage:

    v ──► PRL prox (§77y, no gradient) ──► z ──► z + R(features) ──► DRUNet(σ_k) ──► next v

R is one RefineHead shared by the 8 stages, zero-initialised (the untrained chain is §77y's PRL).
Every feature is available on a real image (user, 19 Nov): y, the stage's z, the y-space residual
M(y − H′z), the light mask from y, the data mask, GyroDeblurNet's 16-channel field of the model
operator H′ (the measured gyro, never the rendering H) and the stage level log σ_k.

019 §77ac: `head=None, train_prior=True` is PRL + a fine-tuned DRUNet (no residual): the same
forward, the prior trainable, each stage's DRUNet call getting gradient from its own loss only.
"""

import math

import torch
from torch import Tensor, nn

from gyrorestore.drunet import gamma_denoise
from gyrorestore.gyrodeblur import gdn_field
from gyrorestore.pnp import schedule
from gyrorestore.prl import EPS, prl_stage
from gyrorestore.refine import SATURATED, RefineHead

CHANNELS = 3 + 3 + 3 + 1 + 1 + 16 + 1


def features(z: Tensor, y: Tensor, residual: Tensor, mask: Tensor, field: Tensor, level: float,
             scale: tuple[float, float, float] = (1.0, 0.0, 1.0)):  # fmt: skip
    """C×H×W z, y, residual; H×W bool data mask; 16×H/2×W/2 field → CHANNELS×H×W.
    scale = (F, m, s): field / F and (log σ_k − m)/s, fixed constants (§77ab AB2)."""
    light = (y >= SATURATED).any(0, keepdim=True).to(y.dtype)
    up = (field.to(y.dtype) / scale[0]).repeat_interleave(2, -2).repeat_interleave(2, -1)
    up = up[..., : y.shape[-2], : y.shape[-1]]
    lev = torch.full_like(light, (math.log(level) - scale[1]) / scale[2])
    return torch.cat([z, y, residual, light, mask[None].to(y.dtype), up, lev])


class PrlResidual(nn.Module):
    def __init__(self, prior: nn.Module, head: dict | None = None, train_prior: bool = False,
                 scale: tuple[float, float, float] = (1.0, 0.0, 1.0)):  # fmt: skip
        """head: RefineHead kwargs (width, encoder, decoder, middle), None = no residual;
        scale: the features' fixed (F, m, s)."""
        super().__init__()
        self.scale = tuple(scale)
        self.prior = prior.eval().requires_grad_(train_prior)  # §77ab frozen, §77ac fine-tuned
        self.head = None if head is None else RefineHead(**head, channels=CHANNELS)

    def forward(self, y: Tensor, op, mask: Tensor, sigma: float):
        """y C×H×W, op the model operator H′, mask H×W bool → (8 stage outputs, PRL iterations,
        per stage (‖R_k‖/‖z_k‖, mean|R_k|): the collapse watch; empty without a head)."""
        rhos, levels = schedule(sigma, 8)
        y = y.clamp_min(0)
        m3 = mask[None].expand_as(y).to(y.dtype)
        field = gdn_field(op, tuple(y.shape[-2:])).to(y.device)
        with torch.no_grad():
            a = op.adjoint(m3)
        s = sigma**2 / max(float((y * m3).sum() / m3.sum()), EPS)
        v, outs, iters, ratios = y, [], [], []
        for rho, level in zip(rhos, levels, strict=True):
            with torch.no_grad():
                z, n = prl_stage(v.detach(), y, op, m3, v.detach(), float(rho) / sigma**2, s, a)
                residual = m3 * (y - op.forward(z))
            if self.head is not None:
                f = features(z, y, residual, mask, field, float(level), self.scale)
                r = self.head.correction(f[None])[0]
                ratios.append((float(r.detach().norm() / z.norm().clamp_min(EPS)),
                               float(r.detach().abs().mean())))  # fmt: skip
                z = z + r
            v = gamma_denoise(self.prior, z, float(level), sigma_map=False)
            outs.append(v)
            iters.append(n)
        return outs, iters, ratios
