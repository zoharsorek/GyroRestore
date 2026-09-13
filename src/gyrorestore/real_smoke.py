"""Protocol 006: explicitly uncalibrated capture execution, never benchmark eligibility."""

import csv
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import tifffile
import torch
from PIL import Image

from gyrorestore.data import ClockMap, read_camera, read_yost
from gyrorestore.device import select_device
from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.intake import read_raw, sha256
from gyrorestore.ircnn import CHECKPOINT_SHA256 as IRCNN_SHA256
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import from_exposure
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import restore_pnp, schedule


def run(
    root, checkpoint, output, *, frame_id=1, size=256, device="mps", method="dpir", parameters=None
):
    """Use fixed nominal assumptions; do not create or alter a calibration manifest."""
    if method not in {"dpir", "ircnn"} or (parameters is not None and method != "ircnn"):
        raise ValueError("scalar parameters require IRCNN; method must be dpir or ircnn")
    root, output = Path(root), Path(output)
    paths = [
        root / "camera_timestamps.csv",
        root / "imu_yost.csv",
        root / f"frame_{frame_id:06d}.tiff",
    ]
    hashes = {p.name: sha256(p) for p in paths}
    camera, imu, raw = read_camera(paths[0]), read_yost(paths[1]), read_raw(paths[2])
    if raw.ndim != 2 or raw.dtype != np.uint16 or size < 8 or size % 8 or size > min(raw.shape):
        raise ValueError("smoke requires Mono16 and an in-bounds crop divisible by eight")
    frame = next(f for f in camera if f.frame_id == frame_id)
    with paths[0].open(newline="") as stream:
        first_host = int(next(csv.DictReader(stream))["system_time_ns"])
    # Integer subtraction before seconds conversion protects the Unix-epoch precision.
    origin = int(imu.host_ns[0])
    camera_clock = ClockMap(camera[0].hardware_ns, (first_host - origin) * 1e-9, 1e-9)
    start, end = frame.interval(camera_clock, timestamp_event="start")
    times = ClockMap(int(imu.ticks[0]), 0.0, 1e-6)(imu.ticks)
    lo = max(int(np.searchsorted(times, start, side="right")) - 1, 0)
    hi = min(int(np.searchsorted(times, end, side="left")) + 1, len(times))
    if start < times[0] or end > times[-1] or (np.diff(times[lo:hi]) > 0.005).any():
        raise ValueError("provisional clock mapping fails exposure bracketing or 5 ms gap limit")
    height, width = raw.shape
    top, left = (height - size) // 2, (width - size) // 2
    crop = raw[top : top + size, left : left + size]
    focal = 8000 / 3.45
    k = np.array([[focal, 0, width / 2 - left], [0, focal, height / 2 - top], [0, 0, 1.0]])
    started = perf_counter()
    field = from_exposure(times - start, imu.gyro, k, (size, size), 0.0, end - start)
    cpu_op = field.operator()
    target = select_device(device)
    op = MotionBlur(
        cpu_op.homographies.to(target),
        cpu_op.weights.to(target),
        (size, size),
        mask=cpu_op.mask.to(target),
    )
    image = torch.from_numpy(crop.astype(np.float32) / 65535)[None].to(target)
    mask = op.mask[None] & (image > 0) & (image < 1)
    generator = torch.Generator().manual_seed(6006)
    a = torch.randn(image.shape, generator=generator).to(target)
    b = torch.randn(image.shape, generator=generator).to(target)
    lhs, rhs = (op.forward(a) * b).sum(), (a * op.adjoint(b)).sum()
    adjoint_error = float((lhs - rhs).abs() / torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1))
    multipliers = None
    if method == "dpir":
        model = load_drunet(checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
        result = restore_pnp(
            image,
            op.forward,
            op.adjoint,
            lambda x, s: denoise(model, x, s),
            noise_sigma=2 / 255,
            mask=mask,
            cg_steps=100,
        )
    else:
        model = PenaltyHQS(
            load_stages(checkpoint, schedule(2 / 255, 8)[1], device=device), noise_sigma=2 / 255
        ).to(device)
        if parameters is not None:
            state = torch.load(parameters, weights_only=True, map_location="cpu")
            if (
                state["checkpoint_sha256"] != IRCNN_SHA256
                or state["theta"].shape != (8,)
                or not state["theta"].isfinite().all()
            ):
                raise ValueError("incompatible learned IRCNN parameters")
            with torch.no_grad():
                model.theta.copy_(state["theta"].to(device))
        with torch.no_grad():
            estimate, records = model(image, op, mask=mask, diagnostics=True)
        multipliers = model.multipliers().detach().cpu().tolist()
        result = SimpleNamespace(image=estimate, solves=[SimpleNamespace(**r) for r in records])
    restored = result.image.cpu().numpy()[0]
    elapsed = perf_counter() - started
    unchanged = hashes == {p.name: sha256(p) for p in paths}

    def reblur_rmse(candidate):
        return float((op.forward(candidate) - image)[mask].square().mean().sqrt())

    accepted = bool(
        unchanged
        and np.isfinite(restored).all()
        and adjoint_error <= 1e-5
        and all(s.converged for s in result.solves)
    )
    report = {
        "scope": "uncalibrated real-data smoke; not physical validation",
        "status": "passed" if accepted else "failed",
        "eligible_for_quality_claim": False,
        "capture": root.name,
        "frame_id": frame_id,
        "raw_hashes": hashes,
        "raw_unchanged": unchanged,
        "crop_xywh": [left, top, size, size],
        "device": device,
        "exposure_ms": frame.duration_ns / 1e6,
        "imu_bracketing_samples": hi - lo,
        "max_device_gap_ms": float(np.diff(times[lo:hi]).max() * 1000),
        "assumptions": {
            "clocks": "first host anchors; Yost microseconds; camera event is exposure start",
            "intrinsics": k.tolist(),
            "camera_from_imu": "identity, unverified",
            "bias": "zero, unverified",
            "domain": "global shutter, no distortion correction",
            "radiometry": "Mono16 / 65535; zero black level, unverified",
            "noise_sigma": 2 / 255,
            "motion": "GyroDeblurNet; 11 linear resamples, nine inverse poses, trapezoidal weights",
        },
        "checkpoint_sha256": GRAY_CHECKPOINT_SHA256 if method == "dpir" else IRCNN_SHA256,
        "restoration_method": method,
        "penalty_multipliers": multipliers,
        "parameter_file_sha256": None if parameters is None else sha256(parameters),
        "wall_seconds": elapsed,
        "retained_fraction": float(mask.float().mean()),
        "max_predicted_rms_blur_px": float(op.blur_magnitude().max()),
        "relative_adjoint_error": adjoint_error,
        "input_range": [float(image.min()), float(image.max())],
        "output_range": [float(restored.min()), float(restored.max())],
        "reblur_rmse_input": reblur_rmse(image),
        "reblur_rmse_output": reblur_rmse(result.image),
        "reference_metrics": None,
        "solves": [{k: v for k, v in vars(s).items() if k != "image"} for s in result.solves],
    }
    output.mkdir(parents=True, exist_ok=False)
    tifffile.imwrite(output / "raw_crop.tiff", crop)
    tifffile.imwrite(output / "restored.tiff", restored)
    tifffile.imwrite(output / "mask.tiff", mask.cpu().numpy()[0].astype(np.uint8) * 255)
    np.save(output / "camera_motion_field.npy", field.vectors)
    np.save(output / "point_homographies.npy", field.point_homographies)
    preview = np.concatenate((crop.astype(np.float32) / 65535, restored), axis=1)
    Image.fromarray((np.clip(preview, 0, 1) * 255).astype(np.uint8)).save(output / "comparison.png")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
