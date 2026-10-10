"""Explicit float32 accelerator execution; calibration/sensitivities stay on CPU."""

import os

import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise


def select_device(name: str) -> torch.device:
    if name not in {"cpu", "mps", "cuda"}:
        raise ValueError("validated device options are cpu, mps or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable on this host")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable on this host")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("disable global MPS fallback; this path requires explicit placement")
    return torch.device(name)


def move_problem(observed, operator, noise, device):
    """Transfer an already-calibrated float32 problem; do not integrate clocks on MPS."""
    target = select_device(device)
    op = MotionBlur(
        operator.homographies.to(target),
        operator.weights.to(target),
        operator.shape,
        mask=operator.mask.to(target),
    )
    covariance = LowRankNoise(
        noise.variance.to(target), noise.modes.to(target), mask=noise.mask.to(target)
    )
    return observed.to(target), op, covariance
