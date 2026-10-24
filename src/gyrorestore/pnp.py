"""DPIR schedule and matrix-free plug-and-play HQS for a supplied non-blind operator.

Schedule adapted from cszn/DPIR utils/utils_pnp.py, revision
15bca3fcc1f3cc51a1f99ccf027691e278c19354. Copyright (c) 2020 Kai Zhang.
MIT; see THIRD_PARTY_NOTICES/DPIR.txt. Spatial solves are our adaptation.
"""

from dataclasses import dataclass

import numpy as np
import pywt
import torch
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
):
    """Alternate (HᵀMH+rho I) solves and a frozen denoiser; return final denoising.

    Homoscedastic likelihood only. M is a fixed observation mask. Rho follows DPIR's
    *unweighted* normal equations; do not pass a noise-whitened forward operator.
    Nonconverged solves remain visible in the result and do not establish acceptance.
    `initial` replaces the observation as the first iterate (e.g. another restorer's output);
    `start_sigma` is the schedule's first denoising level.
    `robust_scale` c enables IRLS: from the second stage on, each pixel's data weight is
    1 / (1 + r^2 / c^2), r^2 the channel-mean squared residual of the current iterate.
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
    rhs_data = adjoint(observed * valid)
    image = observed.clone() if initial is None else initial.clone()
    if image.shape != observed.shape or image.dtype != observed.dtype:
        raise ValueError("initial must match the observation's shape and dtype")
    solves = []
    weight = valid.to(observed.dtype)
    for stage, (rho, sigma) in enumerate(zip(rhos, levels, strict=True)):
        if robust_scale is not None and stage > 0:
            squared = (forward(image) - observed).square().mean(0, keepdim=True)
            weight = valid * (1 / (1 + squared / robust_scale**2))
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
    return PnpResult(image, tuple(solves), tuple(float(s) for s in levels))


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
