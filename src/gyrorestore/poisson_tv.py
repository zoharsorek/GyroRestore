"""Experimental Poisson + smoothed TV proximal steps, followed by a frozen prior.

The quadratic coupling to the previous denoised image is retained. This changes
the data/prior model as well as the optimizer; it is not merely another CG solver.
Processed camera RGB requires a Poisson surrogate, not a photon-count claim.
"""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from gyrorestore.pnp import schedule


@dataclass(frozen=True)
class TVSolve:
    image: torch.Tensor
    iterations: int
    converged: bool
    projected_kkt: float
    objective: float
    history: tuple[float, ...]


@dataclass(frozen=True)
class TVPnpResult:
    image: torch.Tensor
    solves: tuple[TVSolve, ...]
    noise_levels: tuple[float, ...]
    shot_scale: float


def poisson_tv_energy(
    x, y, forward, prior, mask, background, beta, shot_scale, lambda_tv, eps_counts, eps_tv
):
    """Mean energy; channelwise isotropic smooth TV, zero boundary differences.

    Sum terms have a common CHW normalization. eps_counts is an explicitly added
    tiny mean offset inside the log; no clamped-gradient/log mismatch is used.
    """
    mu = forward(x) + background
    if mu.shape != y.shape or not mu.isfinite().all() or (mu < 0).any():
        raise ValueError("forward plus background must be finite, nonnegative and match y")
    data = ((mu - y * (mu + eps_counts).log()) * mask).sum() / shot_scale
    dx = F.pad(x[..., 1:] - x[..., :-1], (0, 1))
    dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    tv = (torch.sqrt(dx.square() + dy.square() + eps_tv**2) - eps_tv).sum()
    return (data + lambda_tv * tv + 0.5 * beta * (x - prior).square().sum()) / x.numel()


@torch.enable_grad()
def poisson_tv_prox(
    y,
    forward,
    prior,
    *,
    beta,
    shot_scale,
    lambda_tv,
    mask=None,
    background=0.0,
    lr=0.01,
    max_steps=500,
    kkt_tolerance=1e-3,
    eps_counts=1e-6,
    eps_tv=1e-3,
    cosine=False,
):
    """Projected AdamW (weight_decay=0); optimize only the reconstructed image.

    Stops on a fresh projected-gradient KKT residual, not small iterate movement.
    Residual uses the SUM-energy gradient: ||x-[x-grad F]+||/max(1,||x||).
    A cap is reported as nonconvergence. Adam moments reset at every outer stage.
    cosine: lr decays to 0 over max_steps (CosineAnnealingLR); constant-lr Adam jitters at
    ~lr around the optimum and cannot meet a tight KKT tolerance.
    """
    values = (beta, shot_scale, lr, kkt_tolerance, eps_counts, eps_tv)
    if not all(math.isfinite(v) and v > 0 for v in values) or (
        not math.isfinite(lambda_tv)
        or lambda_tv < 0
        or not isinstance(max_steps, int)
        or max_steps < 1
    ):
        raise ValueError("positive finite solver scales/budget and nonnegative TV required")
    if (
        y.ndim != 3
        or not y.is_floating_point()
        or not y.isfinite().all()
        or (y < 0).any()
        or prior.shape != y.shape
        or prior.dtype != y.dtype
        or prior.device != y.device
        or not prior.isfinite().all()
    ):
        raise ValueError("require finite nonnegative CHW y and matching finite prior")
    mask = torch.ones_like(y, dtype=torch.bool) if mask is None else mask
    if (
        mask.shape != y.shape
        or mask.device != y.device
        or mask.dtype != torch.bool
        or not mask.any()
    ):
        raise ValueError("require nonempty boolean observation mask matching y")
    background = torch.as_tensor(background, dtype=y.dtype, device=y.device)
    if not background.isfinite().all() or (background < 0).any():
        raise ValueError("background must be finite nonnegative in the same intensity units")
    y, prior = y.detach(), prior.detach()
    x = torch.nn.Parameter(prior.clone().clamp_min(0))
    optimizer = torch.optim.AdamW([x], lr=lr, weight_decay=0.0)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_steps) if cosine else None
    history = []
    step = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        loss = poisson_tv_energy(
            x, y, forward, prior, mask, background, beta, shot_scale, lambda_tv, eps_counts, eps_tv
        )
        loss.backward()
        if not loss.isfinite() or not x.grad.isfinite().all():
            raise RuntimeError("nonfinite Poisson-TV objective or image gradient")
        with torch.no_grad():
            gradient = x.grad * x.numel()
            residual = float((x - (x - gradient).clamp_min(0)).norm() / x.norm().clamp_min(1))
            objective = float(loss.detach())
        history.append(objective)
        converged = residual <= kkt_tolerance
        if converged or step == max_steps:
            break
        optimizer.step()
        if decay is not None:
            decay.step()
        with torch.no_grad():
            x.clamp_(min=0)
        step += 1
    return TVSolve(x.detach().clone(), step, converged, residual, objective, tuple(history))


@torch.no_grad()
def restore_poisson_tv(
    y,
    forward,
    denoiser,
    *,
    noise_sigma,
    lambda_tv,
    mask=None,
    stages=8,
    shot_scale=None,
    background=0.0,
    **solver_options,
):
    """Eight-stage option: Poisson-TV quadratic prox -> existing denoiser.

    beta_k=rho_k/noise_sigma² matches the existing penalized-RL convention. If
    shot_scale is omitted, s=noise_sigma²/mean(masked y), a GLOBAL curvature match
    for normalized RGB, not a fitted physical camera noise model. True counts
    require explicit shot_scale/intensity/background calibration.
    """
    rhos, levels = schedule(noise_sigma, stages)
    valid = torch.ones_like(y, dtype=torch.bool) if mask is None else mask
    if valid.shape != y.shape or valid.dtype != torch.bool or not valid.any():
        raise ValueError("require nonempty boolean mask matching observations")
    if shot_scale is None:
        shot_scale = noise_sigma**2 / max(float(y[valid].mean()), 1e-6)
    image, solves = y.detach().clone(), []
    for rho, level in zip(rhos, levels, strict=True):
        result = poisson_tv_prox(
            y,
            forward,
            image,
            beta=float(rho) / noise_sigma**2,
            shot_scale=shot_scale,
            lambda_tv=lambda_tv,
            mask=valid,
            background=background,
            **solver_options,
        )
        image = denoiser(result.image, float(level))
        if (
            image.shape != y.shape
            or image.dtype != y.dtype
            or image.device != y.device
            or not image.isfinite().all()
        ):
            raise ValueError("denoiser must return a finite image matching y")
        solves.append(result)
    return TVPnpResult(image, tuple(solves), tuple(float(v) for v in levels), float(shot_scale))
