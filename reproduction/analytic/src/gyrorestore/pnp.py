"""DPIR schedule and matrix-free plug-and-play HQS for a supplied non-blind operator.

Schedule adapted from cszn/DPIR utils/utils_pnp.py, revision
15bca3fcc1f3cc51a1f99ccf027691e278c19354. Copyright (c) 2020 Kai Zhang.
MIT; see THIRD_PARTY_NOTICES/DPIR.txt. Spatial solves are our adaptation.
"""

from dataclasses import dataclass

import numpy as np
import pywt
import torch
import torch.nn.functional as F
from scipy.stats import norm
from torch import Tensor

from gyrorestore.solver import CGResult, conjugate_gradient


def schedule(noise_sigma, stages=8, start_sigma=49 / 255):
    """Original logarithmic DPIR schedule, unit-range standard deviations, w=1."""
    if (
        stages < 1
        or not np.isfinite([noise_sigma, start_sigma]).all()
        or noise_sigma <= 0
        or start_sigma <= 0
    ):
        raise ValueError("require positive finite noise levels and stage count")
    levels = np.logspace(np.log10(start_sigma * 255), np.log10(noise_sigma * 255), stages)
    levels = levels.astype(np.float32) / 255
    rhos = 0.23 * max(noise_sigma, 0.001) ** 2 / levels**2
    return rhos, levels


@dataclass(frozen=True)
class PnpResult:
    image: Tensor
    solves: tuple[CGResult, ...]
    noise_levels: tuple[float, ...]
    robust: Tensor | None = None  # final robust weights (1, H, W) when IRLS is on


@torch.no_grad()
def restore_pnp(
    observed,
    forward,
    adjoint,
    denoiser,
    *,
    noise_sigma,
    stages=8,
    cg_steps=300,
    rtol=1e-5,
    mask=None,
    initial=None,
    start_sigma=49 / 255,
    robust_scale=None,
    robust_freeze=None,
    robust_sigmas=None,
    saturated=None,
    clip_level=0.98,
    data_weight=None,
    noise_map=None,
):
    """Alternate (HᵀMH+rho I) solves and a frozen denoiser; return final denoising.

    Homoscedastic likelihood only. M is a fixed observation mask. Rho follows DPIR's
    *unweighted* normal equations; do not pass a noise-whitened forward operator.
    Nonconverged solves remain visible in the result and do not establish acceptance.
    `initial` replaces the observation as the first iterate (e.g. another restorer's output);
    `start_sigma` is the schedule's first denoising level.
    `robust_scale` c enables IRLS: from the second stage on, each pixel's data weight is
    1 / (1 + r^2 / c^2), r^2 the channel-mean squared residual of the current iterate.
    `robust_sigmas` m sets c = m · noise_sigma (019 §25: c = 3σ, same linear domain as y).
    `robust_freeze` k (019 §25 S2b): the weights are computed once, from the iterate entering
    stage k (0-based), and kept for the later stages; earlier stages are unweighted.
    `saturated` (019 §25 S2a, Whyte et al.): boolean C×H×W clipped observations, disjoint from
    `mask`; each enters with weight 1 only where the current (H x) < clip_level (one-sided
    y = clip(Hx) likelihood), re-evaluated at every stage. Total data weight per pixel:
    (mask ? 1 : saturated ? [H x < clip_level] : 0) × robust weight.
    `data_weight` (019 §26 T5): a fixed 1×H×W weight in (0, 1] used as the robust weight from
    stage 0 on; exclusive with IRLS.
    `noise_map` (019 §73 B2): per-pixel noise σ_i (C×H×W or 1×H×W, > 0). Each pixel's data
    weight is multiplied by (noise_sigma / σ_i)² (capped at 1: noise_sigma is the reference, the
    schedule's terminal level), and `robust_sigmas` m then scales per pixel, c_i = m · σ_i
    (channel mean). None keeps the homoscedastic path exactly.
    """
    if observed.ndim != 3 or not observed.is_floating_point() or not observed.isfinite().all():
        raise ValueError("observed must be finite floating C×H×W")
    valid = torch.ones_like(observed, dtype=torch.bool) if mask is None else mask
    if (
        valid.shape != observed.shape
        or valid.dtype != torch.bool
        or valid.device != observed.device
    ):
        raise ValueError("mask must be boolean with the observation shape and device")
    if not valid.any():
        raise ValueError("at least one observation is required")
    rhos, levels = schedule(noise_sigma, stages, start_sigma)
    if data_weight is not None and (robust_scale is not None or robust_sigmas is not None):
        raise ValueError("data_weight and IRLS are exclusive")
    robust = torch.ones_like(observed[:1]) if data_weight is None else data_weight
    if robust.shape != observed[:1].shape or not ((robust > 0) & (robust <= 1)).all():
        raise ValueError("data_weight must be 1×H×W in (0, 1]")
    hetero = 1.0
    if noise_map is not None:
        if noise_map.shape not in (observed.shape, observed[:1].shape) or not (noise_map > 0).all():
            raise ValueError("noise_map must be positive, C×H×W or 1×H×W")
        hetero = (float(noise_sigma) / noise_map).square().clamp(max=1)
    rhs_data = adjoint(observed * valid * robust * hetero)
    image = observed.clone() if initial is None else initial.clone()
    if image.shape != observed.shape or image.dtype != observed.dtype:
        raise ValueError("initial must match the observation's shape and dtype")
    if robust_sigmas is not None:
        robust_scale = robust_sigmas * (
            float(noise_sigma) if noise_map is None else noise_map.mean(0, keepdim=True)
        )
    if saturated is not None and (saturated.shape != observed.shape or (saturated & valid).any()):
        raise ValueError("saturated must match the observation and be disjoint from mask")
    solves = []
    weight = valid.to(observed.dtype)
    for stage, (rho, sigma) in enumerate(zip(rhos, levels, strict=True)):
        refresh = robust_scale is not None and (
            stage == robust_freeze if robust_freeze is not None else stage > 0
        )
        if refresh:
            squared = (forward(image) - observed).square().mean(0, keepdim=True)
            robust = 1 / (1 + squared / robust_scale**2)
        active = valid if saturated is None else valid | (saturated & (forward(image) < clip_level))
        weight = active * robust * hetero
        if refresh or saturated is not None:
            rhs_data = adjoint(observed * weight)
        penalty = float(rho)
        solve = conjugate_gradient(
            lambda x, penalty=penalty, weight=weight: adjoint(forward(x) * weight) + penalty * x,
            rhs_data + penalty * image,
            initial=image,
            steps=cg_steps,
            rtol=rtol,
        )
        image = denoiser(solve.image, float(sigma))
        if (
            image.shape != observed.shape
            or image.dtype != observed.dtype
            or image.device != observed.device
            or not image.isfinite().all()
        ):
            raise ValueError("denoiser must return a finite image matching the observation")
        solves.append(solve)
    final = robust if robust_scale is not None else None
    return PnpResult(image, tuple(solves), tuple(float(s) for s in levels), final)


def _detail_footprint(n):
    """Boolean (coefficients x samples): which inputs reach each 1-D db2 detail coefficient."""
    return pywt.dwt(np.eye(n), "db2", axis=1)[1].T != 0


def blind_sigma(image, support):
    """skimage.estimate_sigma (db2 'dd' median / 0.6745, channel mean), inside a support.

    Only HH coefficients whose whole filter footprint lies in `support` are used, so pixels
    outside it cannot contribute (002 A4). Exact-zero coefficients are dropped, as skimage
    does. With an all-true support this equals skimage's channel-averaged estimate.
    """
    image, support = np.asarray(image, np.float64), np.asarray(support, bool)
    if image.ndim != 3 or support.shape != image.shape[:2]:
        raise ValueError("expected H x W x C image and H x W support")
    rows, cols = _detail_footprint(image.shape[0]), _detail_footprint(image.shape[1])
    outside = (~support).astype(np.float64)
    usable = rows.astype(np.float64) @ outside @ cols.T.astype(np.float64) == 0
    sigmas = []
    for c in range(image.shape[2]):
        detail = pywt.dwtn(image[..., c], "db2")["dd"][usable]
        detail = detail[detail != 0]
        if not detail.size:
            raise ValueError("support leaves no usable wavelet coefficients")
        sigmas.append(np.median(np.abs(detail)) / norm.ppf(0.75))
    return float(np.mean(sigmas))


def ensemble_operator(forwards, adjoints):
    """019 §24 T1: robust LS over an H ensemble, (1/J) Σ_j ||H_j x − y||², for restore_pnp.

    forward stacks J×C×H×W; adjoint sums over J (scaled 1/J) and takes either that stack or the
    C×H×W observation broadcast to all members, so restore_pnp's normal operator becomes
    (1/J) Σ H_jᵀ M H_j and its right side (1/J) Σ H_jᵀ M y. Not for robust_scale (IRLS).
    """
    if len(forwards) != len(adjoints) or not forwards:
        raise ValueError("need matching, non-empty forward/adjoint lists")
    count = len(forwards)

    def forward(x):
        return torch.stack([f(x) for f in forwards])

    def adjoint(r):
        parts = r if r.ndim == 4 else [r] * count
        return sum(a(p) for a, p in zip(adjoints, parts, strict=True)) / count

    return forward, adjoint


def noise_level_function(image, support, highpass="box5", bins=16, min_pixels=500):
    """019 §73 B2: per-channel noise-level function σ²(μ) = a·μ + b, fitted from the image alone.

    image: C×H×W linear RGB; support: H×W bool. Local mean μ = 5×5 box; the high-pass residual is
    y − box5(y) (white-noise variance factor 24/25) or the 5-point Laplacian (factor 20). Unclipped
    (0 < y < 0.98) support pixels, 2-px eroded, in `bins` equal-count μ bins; per bin the MAD²
    variance (bins with ≥ `min_pixels`); non-negative least squares on [μ, 1].
    Returns (a, b): C-element float64 arrays.
    """
    from scipy.optimize import nnls

    y = image.double()[None]
    mu = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)[0]
    if highpass == "box5":
        r, factor = y[0] - mu, 24 / 25
    elif highpass == "laplacian":
        k = y.new_tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]).expand(y.shape[1], 1, 3, 3)
        r, factor = F.conv2d(y, k, padding=1, groups=y.shape[1])[0], 20.0
    else:
        raise ValueError("highpass must be 'box5' or 'laplacian'")
    inner = F.max_pool2d((~support).double()[None, None], 5, 1, 2)[0, 0] == 0
    a, b = np.zeros(len(r)), np.zeros(len(r))
    for c in range(len(r)):
        ok = inner & (image[c] > 0) & (image[c] < 0.98)
        m, v = mu[c][ok].numpy(), r[c][ok].numpy()
        edges = np.quantile(m, np.linspace(0, 1, bins + 1))
        rows, rhs = [], []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            sel = (m >= lo) & (m <= hi)
            if sel.sum() < min_pixels:
                continue
            mad = np.median(np.abs(v[sel] - np.median(v[sel]))) / norm.ppf(0.75)
            rows.append([m[sel].mean(), 1.0])
            rhs.append(mad**2 / factor)
        if len(rows) >= 2:
            a[c], b[c] = nnls(np.array(rows), np.array(rhs))[0]
    return a, b


def noise_map(image, a, b, floor=1e-3):
    """σ_i = sqrt(a·μ_i + b) per channel (μ = 5×5 box mean), floored: C×H×W."""
    mu = F.avg_pool2d(image.double()[None], 5, 1, 2, count_include_pad=False)[0]
    var = mu * mu.new_tensor(a)[:, None, None] + mu.new_tensor(b)[:, None, None]
    return var.clamp_min(floor**2).sqrt().to(image.dtype)
