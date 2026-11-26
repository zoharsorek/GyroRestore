"""GyroDeblurNet's RSBlur training synthesis: saturation and camera noise on linear blur.

Reproduces steps 1-8 of the vendored train.py, with its constants and matrices, on
linear-RGB tensors (the GyroBlur-Synth PNG convention). Training avg_blur is clean; the
published pipeline adds this synthesis on the fly, and the test split has it baked in.
Randomness is explicit so a training loader and a sigma derivation can reproduce draws.
"""

import json
from dataclasses import dataclass

import numpy as np
import scipy.io
import torch
from torch import Tensor

from gyrorestore.gyrodeblur import VENDOR
from gyrorestore.intake import sha256

SHOT_LOG = (-10.000993824378506, -9.334882426674499)  # ISO 100-1600
READ_SLOPE, READ_INTERCEPT, READ_JITTER = 3.15578751, 10.00035141523999, 0.5**2
ALPHA, GAIN_R, GAIN_B = (3.0, 5.0), (1.9, 2.4), (1.5, 1.9)
MATRICES = (
    ("CCM_matrix.mat", "colorCorrectionMatrix"),
    ("M_lin2xyz.mat", "M"),
    ("M_xyz2lin.mat", "M"),
)


@dataclass(frozen=True)
class Draw:
    alpha: float
    shot: float  # shot-noise variance factor beta_1
    read: float  # read-noise variance beta_2
    gain_r: float
    gain_b: float


def matrices() -> tuple[Tensor, Tensor, Tensor]:
    """Hash-verified CCM, lin2xyz and xyz2lin from the vendored RSBlur files."""
    digests = json.loads((VENDOR / "ORIGIN.json").read_text())["binary_files"]
    out = []
    for name, key in MATRICES:
        path = VENDOR / "RSBlur" / name
        if sha256(path) != digests[f"RSBlur/{name}"]:
            raise ValueError(f"RSBlur matrix checksum mismatch: {name}")
        out.append(torch.from_numpy(scipy.io.loadmat(path)[key]).float())
    return tuple(out)


def sample(rng: np.random.Generator) -> Draw:
    """Parameters drawn as train.py draws them (its std is 0.5 ** 2, kept as written)."""
    alpha = rng.uniform(*ALPHA)
    shot_log = rng.uniform(*SHOT_LOG)
    read_log = READ_SLOPE * shot_log + READ_INTERCEPT + rng.normal(0, READ_JITTER)
    return Draw(alpha, 2**shot_log, 2**read_log, rng.uniform(*GAIN_R), rng.uniform(*GAIN_B))


def synthesize(
    blur: Tensor,
    sat_mask: Tensor,
    draw: Draw,
    mats: tuple[Tensor, Tensor, Tensor],
    generator: torch.Generator | None = None,
    *,
    noise: bool = True,
) -> Tensor:
    """... x H x W x 3 linear RGB in [0, 1] -> saturated, noisy linear RGB (train.py 1-8)."""
    if blur.shape[-1] != 3 or sat_mask.shape != blur.shape:
        raise ValueError("blur and sat_mask must share a ... x H x W x 3 shape")
    ccm, lin2xyz, xyz2lin = (m.to(blur) for m in mats)
    gains = blur.new_tensor([draw.gain_r, 1.0, draw.gain_b])
    x = torch.clip(blur + draw.alpha * sat_mask, 0, 1)  # 1 saturation
    x = x @ lin2xyz @ torch.linalg.inv(ccm) / gains  # 2-4 to camera RAW
    if noise:  # 5 shot (Poisson) + read (Gaussian)
        x = torch.poisson(x.clamp_min(0) / draw.shot, generator=generator) * draw.shot
        read = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
        x = x + read * np.sqrt(draw.read)
    x = torch.clip(x * gains, 0, 1)  # 6 white balance
    return torch.clip(x @ ccm @ xyz2lin, 0, 1)  # 7-8 back to linear RGB
