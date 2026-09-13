"""Calibrated local TIFF-to-restoration path, retaining masks and numerical diagnostics."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tifffile
import torch

from gyrorestore.baselines import center_psf, tikhonov, tv_restore, wiener
from gyrorestore.data import read_camera, read_yost
from gyrorestore.device import move_problem
from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.experiment import RunConfig, build_model, provenance
from gyrorestore.geometry import exposure_homographies
from gyrorestore.gyrodeblur import REVISION
from gyrorestore.intake import calibration_from_dict, read_raw, sha256
from gyrorestore.motion_field import from_exposure
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import restore_pnp
from gyrorestore.uncertainty import LowRankNoise


def _verified_file(root, record):
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("manifest files must remain inside the acquisition root")
    if sha256(path) != record["sha256"]:
        raise ValueError(f"raw checksum changed: {record['path']}")
    return path


def restore(
    root,
    manifest,
    frame_id,
    output,
    *,
    method="tikhonov",
    strength=0.01,
    steps=100,
    samples=32,
    device="cpu",
    checkpoint=None,
    motion_source="gyrorestore",
) -> dict:
    """Run a declared deterministic baseline; no real-reference quality claim.

    Calibration is caller-supplied evidence, not hardware validation. Scientific TIFF
    remains float32 without clipping. Preview is linear clip-to-unit-range/uint8 only.
    """
    if method not in {"tikhonov", "tv", "wiener", "separable", "learned", "dpir"}:
        raise ValueError("unknown deterministic restoration method")
    if method in {"learned", "dpir"} and checkpoint is None:
        raise ValueError("learned/DPIR restoration requires an explicit checkpoint")
    if motion_source not in {"gyrorestore", "gyrodeblurnet"}:
        raise ValueError("unknown motion source")
    root, output = Path(root), Path(output)
    record = json.loads(Path(manifest).read_text())
    if record["format_version"] != 1:
        raise ValueError("unsupported manifest version")
    if record["calibration"] is None:
        raise ValueError("verified calibration is unavailable; inspect acquisition first")
    calibration = calibration_from_dict(record["calibration"])
    frames = [f for f in record["frames"] if f["frame_id"] == frame_id]
    if len(frames) != 1:
        raise ValueError("manifest must contain the requested frame exactly once")
    frame = frames[0]
    if not frame["eligible"]:
        raise ValueError(f"frame is not eligible: {frame['exclusions']}")
    camera_path = _verified_file(root, record["camera"])
    imu_path = _verified_file(root, record["imu"])
    image_path = _verified_file(root, frame["image"])
    exposure = next(f for f in read_camera(camera_path) if f.frame_id == frame_id)
    if any(frame[k] != v for k, v in asdict(exposure).items()):
        raise ValueError("manifest exposure metadata differs from raw camera record")
    imu = read_yost(imu_path)
    start, end = exposure.interval(
        calibration.camera_clock, timestamp_event=calibration.timestamp_event
    )
    times = calibration.imu_clock(imu.ticks)
    lo = max(int(np.searchsorted(times, start, side="right")) - 1, 0)
    hi = min(int(np.searchsorted(times, end, side="left")) + 1, len(times))
    if (
        start < times[0]
        or end > times[-1]
        or (np.diff(times[lo:hi]) > calibration.max_imu_gap_s).any()
    ):
        raise ValueError("calibrated IMU bracketing/gap requirement failed")
    image, radiometric_mask = calibration.normalize(read_raw(image_path))
    # Local centering protects precision at long recording offsets, before float32 transfer.
    field = None
    if motion_source == "gyrodeblurnet":
        field = from_exposure(
            times[lo:hi] - start,
            (imu.gyro[lo:hi] - np.asarray(calibration.bias_rad_s))
            @ np.asarray(calibration.camera_from_imu).T,
            calibration.intrinsics,
            calibration.shape,
            0.0,
            end - start,
        )
        op = field.operator()
    else:
        poses, weights = exposure_homographies(
            torch.tensor(times[lo:hi] - start),
            torch.tensor(imu.gyro[lo:hi] - np.asarray(calibration.bias_rad_s)),
            torch.tensor(calibration.intrinsics, dtype=torch.float64),
            0.0,
            end - start,
            samples=samples,
            camera_from_imu=torch.tensor(calibration.camera_from_imu, dtype=torch.float64),
        )
        op = MotionBlur(poses.float(), weights.float(), calibration.shape)
    mask = op.mask[None] & torch.from_numpy(radiometric_mask)
    observed = torch.from_numpy(image)
    noise = LowRankNoise(torch.full_like(observed, calibration.read_variance), mask=mask)
    observed, op, noise = move_problem(observed, op, noise, device)
    output.mkdir(parents=True, exist_ok=False)
    if field is not None:
        np.save(output / "camera_motion_field.npy", field.vectors)
        np.save(output / "point_homographies.npy", field.point_homographies)
    with torch.no_grad():
        if method == "dpir":
            if observed.shape[0] != 1:
                raise ValueError("DPIR CLI currently supports the pinned grayscale checkpoint only")
            model = load_drunet(checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
            result = restore_pnp(
                observed,
                op.forward,
                op.adjoint,
                lambda x, sigma: denoise(model, x, sigma),
                noise_sigma=calibration.read_variance**0.5,
                cg_steps=steps,
                mask=noise.mask,
            )
            restored = result.image
            diagnostics = {
                "checkpoint_sha256": GRAY_CHECKPOINT_SHA256,
                "method": "DPIR spatial adaptation; eight stages, no augmentation/tiling",
                "noise_levels": list(result.noise_levels),
                "solves": [
                    {k: v for k, v in vars(s).items() if k != "image"} for s in result.solves
                ],
            }
        elif method == "learned":
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["format_version"] not in {1, 2}:
                raise ValueError("unsupported checkpoint version")
            settings = RunConfig(**{**state["config"], "device": device})
            if settings.uncertainty != "none":
                raise ValueError(
                    "real learned uncertainty requires calibrated parameter covariance"
                )
            model = build_model(settings)
            model.load_state_dict(state["state_dict"])
            model.eval()
            restored, stages = model(observed, op, noise, diagnostics=True)
            diagnostics = {
                "stages": stages,
                "checkpoint_sha256": sha256(checkpoint),
                "training_scope": "procedural development",
            }
        elif method in {"wiener", "separable"}:
            restored = wiener(
                observed, center_psf(op, separable=method == "separable"), strength=strength
            )
            diagnostics = {"boundary": "periodic", "regularizer": "identity", "closed_form": True}
        else:
            solver = tikhonov if method == "tikhonov" else tv_restore
            solution = solver(observed, op, noise, strength=strength, steps=steps)
            restored = solution.image
            diagnostics = {key: value for key, value in vars(solution).items() if key != "image"}
        if not restored.isfinite().all():
            raise ValueError("nonfinite restoration")
    array = restored.cpu().numpy()
    array = array[0] if array.shape[0] == 1 else array.transpose(1, 2, 0)
    tifffile.imwrite(output / "restored.tiff", array.astype(np.float32))
    tifffile.imwrite(output / "preview.tiff", (np.clip(array, 0, 1) * 255).astype(np.uint8))
    tifffile.imwrite(output / "mask.tiff", mask.all(0).numpy().astype(np.uint8) * 255)
    report = {
        "status": "complete",
        "frame_id": frame_id,
        "method": method,
        "strength": strength,
        "samples": 9 if field is not None else samples,
        "motion_source": motion_source,
        "motion_source_revision": REVISION if field is not None else None,
        "motion_adaptation": "11 linear resamples; inverse point poses; trapezoidal weights"
        if field is not None
        else None,
        "steps": steps,
        "device": device,
        "manifest_sha256": sha256(manifest),
        "calibration_version": calibration.version,
        "calibration_evidence": calibration.evidence,
        "physical_hardware_gate": "not established by this execution",
        "retained_fraction": float(mask.float().mean()),
        "diagnostics": diagnostics,
        "reference_metrics": None,
        "preview_transform": "linear clip [0,1], multiply 255, truncate uint8",
        "provenance": provenance(device),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
