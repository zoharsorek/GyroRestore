"""Matrix-free spatially varying Wiener-style quadratic inversion."""

import math

import torch

from gyrorestore.solver import conjugate_gradient


def wiener_solve(observed, operator, strength, *, mask=None, steps=1000, rtol=1e-5):
    """Solve (A^T M A + strength I)x = A^T M y without a learned prior.

    Zero-mean isotropic Gaussian image/noise assumptions give this special case
    of the linear Wiener/LMMSE estimator. Strength is their variance ratio, but
    a swept strength is just Tikhonov regularization, not an estimated covariance.
    Zero extension and support are inherited from A; no periodic FFT assumption.
    Returns the unclipped solution and true-residual CG convergence diagnostics.
    """
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("strength must be positive and finite")
    valid = operator.mask if mask is None else mask
    if valid.shape != observed.shape[-2:] or valid.dtype != torch.bool or not valid.any():
        raise ValueError("mask must be a nonempty boolean image")
    rhs = operator.adjoint(observed * valid)
    return conjugate_gradient(
        lambda x: operator.adjoint(operator.forward(x) * valid) + strength * x,
        rhs,
        steps=steps,
        rtol=rtol,
    )
