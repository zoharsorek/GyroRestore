"""019 §23 reference-free artefact statistics (definitions frozen before any V1 restoration).

echo_ratio: ghosts from a mistimed H repeat edges at a lag along the motion path. Per tile, the
directional gradient g of the luminance along the tile's motion direction is correlated with its own
shift by lag τ ∈ [MIN_LAG, extent]; the statistic is max_τ Σ g(p)·g(p + τd) / Σ g(p)², a ratio, so a
blurrier restoration (less gradient) cannot score better merely by having less edge energy. The
image value is the gradient-energy-weighted mean over tiles whose motion extent ≥ MIN_LAG.

ripple_ratio: ringing is oscillation in flat areas. Band-pass energy (x − Gaussian(x, RIPPLE_SIGMA))
of x̂ inside the low-gradient region of y, divided by the same band energy of y there (its noise
floor). Detector only (auditor): it falls monotonically with smoothing, so it never selects σ alone.

Both work on display-gamma luminance (z^(1/2.2), the space the outputs are judged in).
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

GAMMA = 2.2
TILE = 64
MIN_LAG = 3  # px: shorter lags are edge width, not echoes
MAX_LAG = 48  # px cap on the searched lag
FLAT_QUANTILE = 0.3  # low-gradient region of y = its lowest 30 % gradient magnitude
RIPPLE_SIGMA = 1.5
RIPPLE_K = 1.5  # §23: final σ = smallest multiplier with ripple_ratio ≤ RIPPLE_K


def luminance(image: Tensor) -> Tensor:
    """C×H×W linear → H×W display-gamma luminance."""
    return image.clamp(0, 1).pow(1 / GAMMA).mean(0)


def tile_motion(homographies: Tensor, shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Per tile centre: unit direction (rows, cols, 2 as (dy, dx)) and extent in px of the motion
    path traced by the exposure's sampling homographies (first-to-farthest principal axis)."""
    height, width = shape
    ys = torch.arange(TILE // 2, height, TILE, dtype=torch.float64)
    xs = torch.arange(TILE // 2, width, TILE, dtype=torch.float64)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack((gx, gy, torch.ones_like(gx)), -1).reshape(-1, 3)
    mapped = torch.einsum("nij,pj->npi", homographies.double(), pts)
    path = mapped[..., :2] / mapped[..., 2:3]  # n × P × (x, y)
    centred = path - path.mean(0, keepdim=True)
    cov = torch.einsum("npi,npj->pij", centred, centred)
    _, vecs = torch.linalg.eigh(cov)
    axis = vecs[..., -1]  # P × (x, y)
    proj = torch.einsum("npi,pi->np", centred, axis)
    extent = proj.max(0).values - proj.min(0).values
    direction = torch.stack((axis[:, 1], axis[:, 0]), -1)  # (dy, dx)
    rows, cols = len(ys), len(xs)
    return direction.reshape(rows, cols, 2).float(), extent.reshape(rows, cols).float()


def _shift(img: Tensor, dy: float, dx: float) -> Tensor:
    """Bilinear shift with border replicate: out(p) = img(p + (dy, dx))."""
    h, w = img.shape
    y = torch.linspace(-1, 1, h, device=img.device) + 2 * dy / max(h - 1, 1)
    x = torch.linspace(-1, 1, w, device=img.device) + 2 * dx / max(w - 1, 1)
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij")[::-1], -1)[None]
    return F.grid_sample(img[None, None], grid, align_corners=True, padding_mode="border")[0, 0]


def echo_ratio(image: Tensor, homographies: Tensor) -> dict:
    """Gradient-energy-weighted mean over tiles of the max normalised lag-correlation of the
    directional gradient along the motion; also returns the image's total gradient energy."""
    lum = luminance(image).float()
    h, w = lum.shape
    direction, extent = tile_motion(homographies.cpu(), (h, w))
    gy = F.pad(lum[1:] - lum[:-1], (0, 0, 0, 1))
    gx = F.pad(lum[:, 1:] - lum[:, :-1], (0, 1))
    total, weight, grad_energy = 0.0, 0.0, float((gy.square() + gx.square()).sum())
    for r in range(direction.shape[0]):
        for c in range(direction.shape[1]):
            length = float(extent[r, c])
            if length < MIN_LAG:
                continue
            dy, dx = (float(v) for v in direction[r, c])
            y0, x0 = r * TILE, c * TILE
            pad = int(math.ceil(min(length, MAX_LAG))) + 1
            ya, yb = max(y0 - pad, 0), min(y0 + TILE + pad, h)
            xa, xb = max(x0 - pad, 0), min(x0 + TILE + pad, w)
            g = (gy * dy + gx * dx)[ya:yb, xa:xb]
            core = (
                slice(y0 - ya, y0 - ya + min(TILE, h - y0)),
                slice(x0 - xa, x0 - xa + min(TILE, w - x0)),
            )
            base = g[core]
            energy = float(base.square().sum())
            if energy <= 1e-12:
                continue
            best = 0.0
            for lag in range(MIN_LAG, int(min(length, MAX_LAG)) + 1):
                shifted = _shift(g, lag * dy, lag * dx)[core]
                best = max(best, float((base * shifted).sum()) / energy)
            total += best * energy
            weight += energy
    return {"echo": total / weight if weight else 0.0, "grad_energy": grad_energy}


def _band(lum: Tensor) -> Tensor:
    radius = int(3 * RIPPLE_SIGMA)
    k = torch.exp(-torch.arange(-radius, radius + 1, dtype=lum.dtype, device=lum.device).square()
                  / (2 * RIPPLE_SIGMA**2))  # fmt: skip
    k = k / k.sum()
    blur = F.conv2d(
        F.pad(lum[None, None], (radius, radius, 0, 0), mode="reflect"), k.view(1, 1, 1, -1)
    )
    blur = F.conv2d(F.pad(blur, (0, 0, radius, radius), mode="reflect"), k.view(1, 1, -1, 1))[0, 0]
    return lum - blur


def ripple_ratio(image: Tensor, observed: Tensor) -> float:
    """Band energy of x̂ over that of y, inside y's low-gradient (flat) region."""
    ly, lx = luminance(observed).float(), luminance(image).float()
    gy = F.pad(ly[1:] - ly[:-1], (0, 0, 0, 1))
    gx = F.pad(ly[:, 1:] - ly[:, :-1], (0, 1))
    mag = (gy.square() + gx.square()).sqrt()
    flat = mag <= torch.quantile(mag.flatten()[:: max(mag.numel() // 200_000, 1)], FLAT_QUANTILE)
    floor = _band(ly)[flat].square().mean()
    return float(_band(lx)[flat].square().mean() / floor.clamp(min=1e-12))
