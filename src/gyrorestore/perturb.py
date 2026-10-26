"""019 §26 H-error generator (ranges frozen by the auditor 25 Oct; literature_reviewer check).

The world (H_true) and the model (H_used) differ the way a real capture would:
- OIS acts on the world: true image motion = gain × gyro rotation.
- Sensor/calibration errors act on the model: t_d offset, constant bias + GDN's measured per-sample
  white noise on the recorded rates, rotation-pivot shift (K's principal point), focal scale.
- Moving objects act on the world only: an extra local linear motion inside a soft mask.
RS readout is not representable by MotionBlur (disclosed).
"""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn import functional as F

# GDN supplement §S2 Tab. S1 (stationary S22, rad/s): per-axis mean, std
WHITE_MEAN = (-5.64e-5, -6.37e-5, 2.14e-4)
WHITE_STD = (8.63e-4, 1.50e-3, 7.66e-4)
TD_STD_MS, TD_CLIP_MS = 6.0, 20.0
BIAS_STD = 0.01
PIVOT_NEAR, PIVOT_FAR_PX, PIVOT_FAR_P = 0.05, 500.0, 0.2  # far: ±500 px at width 1920
FOCAL = 0.02
OIS_P, OIS_RANGE = 0.5, (0.3, 1.0)
OBJECT_P, OBJECT_PX, OBJECT_AREA = 0.5, (30.0, 70.0), (0.02, 0.10)  # px at width 1280 (GDN crops)
CLEAN_P = 0.2


@dataclass(frozen=True)
class Perturbation:
    t_d: float = 0.0  # s
    bias: tuple = (0.0, 0.0, 0.0)  # rad/s
    white: bool = False
    pivot: tuple = (0.0, 0.0)  # principal-point shift (px)
    focal: float = 1.0
    ois: float = 1.0  # world-side gain on the rotation
    obj: dict = field(default_factory=dict)  # centre, radii, angle, length (px); empty = none


def sample(rng, width, height, clean=None):
    """One draw from the frozen ranges; `clean` forces (True) or forbids (False) the clean case."""
    if clean if clean is not None else rng.random() < CLEAN_P:
        return Perturbation()
    t_d = max(-TD_CLIP_MS, min(TD_CLIP_MS, rng.gauss(0, TD_STD_MS))) / 1e3
    if rng.random() < PIVOT_FAR_P:
        far = PIVOT_FAR_PX * width / 1920
        pivot = (rng.uniform(-far, far), rng.uniform(-far, far))
    else:
        pivot = (rng.uniform(-PIVOT_NEAR, PIVOT_NEAR) * width,
                 rng.uniform(-PIVOT_NEAR, PIVOT_NEAR) * height)  # fmt: skip
    obj = {}
    if rng.random() < OBJECT_P:
        area = rng.uniform(*OBJECT_AREA) * width * height
        aspect = rng.uniform(0.5, 2.0)
        ry = math.sqrt(area / math.pi * aspect)
        obj = {"centre": (rng.uniform(0, width), rng.uniform(0, height)),
               "radii": (ry / aspect, ry), "angle": rng.uniform(0, math.pi),
               "direction": rng.uniform(0, 2 * math.pi),
               "length": rng.uniform(*OBJECT_PX) * max(width, height) / 1280}  # fmt: skip
    return Perturbation(
        t_d=t_d,
        bias=tuple(rng.gauss(0, BIAS_STD) for _ in range(3)),
        white=True,
        pivot=pivot,
        focal=1 + rng.uniform(-FOCAL, FOCAL),
        ois=rng.uniform(*OIS_RANGE) if rng.random() < OIS_P else 1.0,
        obj=obj,
    )


def scale(p: Perturbation, k: float) -> Perturbation:
    """019 §30 step 2: error strength k scales every deviation from the identity linearly (t_d,
    bias, pivot, focal − 1, OIS gain − 1, white-noise magnitude, object length; k = 0 drops the
    object). k = 1 returns p itself; k = 0 equals Perturbation()."""
    if k == 1:
        return p
    return Perturbation(
        t_d=p.t_d * k,
        bias=tuple(b * k for b in p.bias),
        white=float(k) if p.white else False,  # magnitude; consumers multiply by float(white)
        pivot=tuple(v * k for v in p.pivot),
        focal=1 + (p.focal - 1) * k,
        ois=1 + (p.ois - 1) * k,
        obj={**p.obj, "length": p.obj["length"] * k} if p.obj and k else {},
    )


def world_rates(rates: Tensor, p: Perturbation) -> Tensor:
    return rates * p.ois


def model_inputs(rates: Tensor, k: Tensor, p: Perturbation, generator=None):
    """(rates, K, nuisance) for H_used: white noise on the recorded rates, pivot/focal on K, t_d and
    bias in the 7-vector nuisance (clock offset, three biases, three extrinsics)."""
    rates = rates.clone()
    if p.white:
        mean, std = rates.new_tensor(WHITE_MEAN), rates.new_tensor(WHITE_STD)
        noise = torch.randn(rates.shape, generator=generator, dtype=rates.dtype)
        w = float(p.white)  # 1.0 for a frozen-range draw (exact), k for scale(p, k)
        rates = rates + mean * w + noise.to(rates.device) * std * w
    k = k.clone()
    k[:2, :2] *= p.focal
    k[0, 2] += p.pivot[0]
    k[1, 2] += p.pivot[1]
    nuisance = torch.zeros(7, dtype=rates.dtype)
    nuisance[0] = p.t_d
    nuisance[1:4] = torch.tensor(p.bias, dtype=rates.dtype)
    return rates, k, nuisance


def object_mask(p: Perturbation, height, width, device=None) -> Tensor:
    """Soft (feathered) ellipse, 1 inside; zeros if no object."""
    if not p.obj:
        return torch.zeros(height, width, device=device)
    yy, xx = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                            torch.arange(width, device=device, dtype=torch.float32),
                            indexing="ij")  # fmt: skip
    cx, cy = p.obj["centre"]
    rx, ry = p.obj["radii"]
    c, s = math.cos(p.obj["angle"]), math.sin(p.obj["angle"])
    u, v = ((xx - cx) * c + (yy - cy) * s) / rx, (-(xx - cx) * s + (yy - cy) * c) / ry
    feather = 4.0 / min(rx, ry)
    return torch.sigmoid((1 - (u.square() + v.square()).sqrt()) / feather)


def add_object(blurred: Tensor, p: Perturbation, samples=16) -> Tensor:
    """World-side moving object: inside the mask, the blurred image gets an extra linear motion of
    `length` px in a uniform direction (mean of `samples` bilinear shifts)."""
    if not p.obj:
        return blurred
    _, h, w = blurred.shape
    m = object_mask(p, h, w, blurred.device)
    dx, dy = math.cos(p.obj["direction"]), math.sin(p.obj["direction"])
    lin = [torch.linspace(-1, 1, n, device=blurred.device) for n in (h, w)]
    yy, xx = torch.meshgrid(*lin, indexing="ij")
    acc = torch.zeros_like(blurred[None])
    for t in torch.linspace(-0.5, 0.5, samples).tolist():
        shift = t * p.obj["length"]
        grid = torch.stack([xx + 2 * shift * dx / (w - 1), yy + 2 * shift * dy / (h - 1)], -1)
        acc += F.grid_sample(blurred[None], grid[None], align_corners=True,
                             padding_mode="reflection")  # fmt: skip  # MPS has no "border"
    acc = acc[0]
    return blurred * (1 - m) + acc / samples * m
