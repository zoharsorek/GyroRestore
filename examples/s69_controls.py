"""Fixed-H eight-stage accuracy and 2x2 regularization controls, without learned changes."""

import numpy as np
import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import schedule
from gyrorestore.solver import conjugate_gradient

ARMS = {
    "repeat_loose": dict(rtol=1e-5, rho_floor=0.0, sigma_floor=0.0),
    "tight": dict(rtol=1e-6, rho_floor=0.0, sigma_floor=0.0),
    "rho_floor": dict(rtol=1e-6, rho_floor=0.001, sigma_floor=0.0),
    "sigma_floor": dict(rtol=1e-6, rho_floor=0.0, sigma_floor=0.015),
    "both": dict(rtol=1e-6, rho_floor=0.001, sigma_floor=0.015),
}


def path(arm):
    settings = ARMS[arm]
    rhos, sigmas = schedule(0.005, 8, 49 / 255)
    return np.maximum(rhos, settings["rho_floor"]), np.maximum(sigmas, settings["sigma_floor"])


@torch.no_grad()
def restore(y, op, denoise, arm, callback, *, cap=1500):
    """Explicit independent rho/sigma controls using the existing checked CG solver."""
    rhos, sigmas = path(arm)
    prior = y.clone()
    rhs_data = op.adjoint(y * op.mask)
    rows = []
    for index, (rho, sigma) in enumerate(zip(rhos, sigmas, strict=True)):
        penalty = float(rho)
        rhs = rhs_data + penalty * prior

        def normal(x, penalty=penalty):
            return op.adjoint(op.forward(x) * op.mask) + penalty * x

        solved = conjugate_gradient(normal, rhs, initial=prior, steps=cap, rtol=ARMS[arm]["rtol"])
        z = denoise(solved.image, float(sigma))
        row = dict(
            stage=index + 1,
            rho=penalty,
            linear_sigma=float(sigma),
            iterations=solved.iterations,
            converged=solved.converged,
            true_residual_norm=solved.residual_norm,
            true_relative_residual=solved.residual_norm / float(rhs.norm()),
        )
        callback(solved.image, z, row)
        rows.append(row)
        prior = z
    return prior, rows


def frozen_stencils(op):
    """Retain actual float32 stencil coefficients; int32 indices suffice for these crops."""
    return [(i.cpu().to(torch.int32), c.cpu()) for i, c in op._cached()]


def cpu_from_stencils(record, blocks):
    """Same discrete H coefficients in float64 arithmetic, without new interpolation."""
    op = MotionBlur(
        record["poses"].double(),
        record["masses"].double(),
        record["shape"],
        mask=record["support"],
        cache_entries=50_000_000,
    )
    op._cache = [(i.long(), c.double()) for i, c in blocks]
    return op
