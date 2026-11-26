"""Portable loader and numerical summaries for forward-attribution evidence bundles."""

import hashlib
import json
from pathlib import Path

import torch

SCHEMA = "gyrorestore.forward-attribution.v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_case(root, case):
    """Read a checksum-verified tensor-only case; requires only Python and PyTorch."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("unsupported evidence schema")
    record = manifest["cases"][str(case)]
    path = root / record["path"]
    if sha256(path) != record["sha256"]:
        raise ValueError("case checksum mismatch")
    result = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if result["case"] != int(case) or result["schema"] != SCHEMA:
        raise ValueError("case identity/schema mismatch")
    return result


def increments(predicted, stages):
    """Ordered processing increments in float64; sum equals final stage minus HX."""
    previous = predicted.double()
    result = {}
    for name, image in stages.items():
        if image.shape != predicted.shape:
            raise ValueError("stage shape mismatch")
        result[name] = image.double() - previous
        previous = image.double()
    return result


def moments(residual, mask):
    if mask.dtype != torch.bool or tuple(mask.shape) != tuple(residual.shape[-2:]):
        raise ValueError("invalid residual mask")
    if not mask.any():
        return dict(pixels=0, rmse=None, mae=None, channels=None)
    values = residual[:, mask].double()
    return dict(
        pixels=int(mask.sum()),
        rmse=float(values.square().mean().sqrt()),
        mae=float(values.abs().mean()),
        channels={
            c: dict(
                rmse=float(v.square().mean().sqrt()),
                mae=float(v.abs().mean()),
                bias=float(v.mean()),
                max_abs=float(v.abs().max()),
            )
            for c, v in zip(["R", "G", "B"], values, strict=True)
        },
    )


def quantization_screen(predicted, stored, mask, step=1 / 255):
    """Exploratory tolerance screen under the truncating-PNG interval hypothesis.

    Stored level y represents [y,y+step); do not fit a brightness offset.
    This is not a source-renderer proof or independent static-region annotation.
    """
    if predicted.shape != stored.shape or step <= 0:
        raise ValueError("mismatched images or nonpositive quantization step")
    delta = predicted.double() - stored.double()
    violation = torch.maximum((-delta).clamp_min(0), (delta - step).clamp_min(0))
    result = moments(violation, mask)
    if not mask.any():
        return result | dict(
            exact_uint8_rgb_fraction=None, within_extra_code_fraction=None, exploratory_pass=None
        )
    values = violation[:, mask]
    exact = (
        (predicted.clamp(0, 1) * 255).floor().to(torch.int16)[:, mask]
        == (stored * 255).round().to(torch.int16)[:, mask]
    ).all(0)
    fraction = float((values <= step + 1e-6).all(0).double().mean())
    passed = int(mask.sum()) >= 512 and fraction >= 0.99 and result["rmse"] <= 0.25 * step
    return result | dict(
        exact_uint8_rgb_fraction=float(exact.double().mean()),
        within_extra_code_fraction=fraction,
        exploratory_pass=passed,
    )
