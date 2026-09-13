"""Explicit float-domain metrics on a fixed shared support."""

import math

import torch
from torch import Tensor


def image_metrics(prediction: Tensor, reference: Tensor, mask: Tensor) -> dict[str, float | None]:
    """Unit-range MSE/PSNR, with no clipping or per-output registration.

    A perfect match has psnr_db=None (mathematically +infinity), preserving strict
    JSON instead of emitting nonstandard Infinity. Masks have full image shape.
    """
    if (
        prediction.shape != reference.shape
        or mask.shape != reference.shape
        or mask.dtype != torch.bool
    ):
        raise ValueError("prediction, reference, and boolean mask must have identical shape")
    if not mask.any() or not prediction.isfinite().all() or not reference.isfinite().all():
        raise ValueError("metrics require finite images and a nonempty mask")
    # Scientific accumulation is explicitly CPU float64, including MPS predictions.
    p, r, support = (
        prediction.detach().cpu().double(),
        reference.detach().cpu().double(),
        mask.cpu(),
    )
    mse = float((p[support] - r[support]).square().mean())
    return {"mse": mse, "psnr_db": None if mse == 0 else -10 * math.log10(mse)}
