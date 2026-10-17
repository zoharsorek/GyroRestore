"""Named evaluator conventions; external-checkpoint reproduction remains a separate gate."""

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from gyrorestore.data import listing

# GyroBlur-Synth geometry and luma: the dataset generator's intrinsics for the 1280x720 crop.
K = np.array([[2139.03493, 0, 640], [0, 2133.82853, 360], [0, 0, 1]])
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

# GyroVD-Syn conventions, read from the GyroDVD release code (rimchang/GyroDVD@bdf3da5,
# inference_GyroVDSyn.py; facts, not copied code): portrait images (frames rotated 90°
# clockwise), Android LENS_INTRINSIC_CALIBRATION intrinsics, camera_from_imu
# diag(1, -1, -1), and stored PNGs = linear ** (1 / 2.2) (RSBlur_util lin2rgb_pt).
V1_K = np.array([[1356.7, 0, 541.6], [0, 1356.7, 965.49], [0, 0, 1]])
V1_CAMERA_FROM_IMU = np.diag([1.0, -1.0, -1.0])
V1_GAMMA = 2.2


def read_gyro(path):
    """Preserve integer nanoseconds; reject nonfinite rates and nonincreasing time."""
    rows = [line.split() for line in Path(path).read_text().splitlines()]
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("require timestamp and three angular velocities")
    times = np.array([int(row[0]) for row in rows], dtype=np.int64)
    rates = np.array([[float(v) for v in row[1:]] for row in rows])
    if not np.isfinite(rates).all() or not (np.diff(times) > 0).all():
        raise ValueError("require finite rates and increasing timestamps")
    return times, rates


def _scores(prediction, reference, *, data_range):
    mse = np.mean((prediction.astype(np.float64) - reference.astype(np.float64)) ** 2)
    psnr = (
        None
        if mse == 0
        else float(peak_signal_noise_ratio(reference, prediction, data_range=data_range))
    )
    return {
        "psnr_db": psnr,
        "ssim": float(
            structural_similarity(
                reference,
                prediction,
                channel_axis=-1,
                data_range=data_range,
                win_size=7,
                gaussian_weights=False,
                use_sample_covariance=True,
            )
        ),
    }


def gyroblur_metrics(prediction: torch.Tensor, reference: np.ndarray) -> dict:
    """GyroBlur-Synth convention: clip then truncate to uint8 RGB, no display gamma.

    Independent adapter of the published evaluation convention, using pinned skimage.
    This does not imply a released checkpoint has been reproduced within G5 tolerance.
    """
    if (
        reference.dtype != np.uint8
        or reference.ndim != 3
        or reference.shape[-1] != 3
        or tuple(prediction.shape) != (3, *reference.shape[:2])
        or not prediction.isfinite().all()
    ):
        raise ValueError(
            "finite C x H x W RGB prediction and matching uint8 H x W x 3 reference required"
        )
    converted = (
        (prediction.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
    )
    return _scores(converted, reference, data_range=255)


def gyrodvd_metrics(prediction: np.ndarray, stored_reference: np.ndarray) -> dict:
    """Saved-byte convention: rotate GT clockwise, discard output alpha, float32/255.

    skimage 0.25.2 compatibility adapter; the pinned legacy 0.17.2 evaluator must still
    be reproduced in its isolated environment before an official benchmark claim.
    """
    if (
        prediction.dtype != np.uint8
        or stored_reference.dtype != np.uint8
        or prediction.ndim != 3
        or stored_reference.ndim != 3
        or prediction.shape[-1] not in (3, 4)
        or stored_reference.shape[-1] != 3
    ):
        raise ValueError("GyroDVD requires stored byte RGB reference and RGB/RGBA output")
    reference = np.rot90(stored_reference, -1).astype(np.float32) / 255
    prediction = prediction[..., :3].astype(np.float32) / 255
    return _scores(prediction, reference, data_range=1.0)


def gyrodvd_ids(sequences: dict[str, list[str]]) -> list[str]:
    """Freeze all 77 x 96 scored IDs; trim two frames at each temporal end."""
    if len(sequences) != 77:
        raise ValueError("official synthetic test requires 77 sequences")
    result = []
    for sequence, frames in sorted(sequences.items()):
        if len(frames) != 100 or len(set(frames)) != 100:
            raise ValueError("each sequence requires 100 unique frame IDs")
        ordered = sorted(
            frames, key=lambda s: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]
        )
        result.extend(f"{sequence}/{frame}" for frame in ordered[2:-2])
    return result


def score_predictions(inputs: dict, references: dict, predictions: dict) -> list[dict]:
    """Score every expected GyroBlur RGB ID, with preregistered return-input failures.

    Inference happens outside this evaluator; reference arrays never reach a model.
    Extra outputs or unmatched input/reference IDs indicate a manifest error.
    """
    if not inputs or set(inputs) != set(references) or not set(predictions) <= set(inputs):
        raise ValueError("input, reference and prediction IDs do not match the frozen manifest")
    rows = []
    for key in sorted(inputs):
        failure = None
        prediction = predictions.get(key)
        if prediction is None:
            failure = "missing_output"
        elif prediction.shape != inputs[key].shape:
            failure = "shape_mismatch"
        elif not prediction.isfinite().all():
            failure = "nonfinite_output"
        output = inputs[key] if failure else prediction
        metrics = gyroblur_metrics(output, references[key])
        rows.append(
            {
                "id": key,
                "failure": failure,
                "used_input_fallback": failure is not None,
                "metrics": metrics,
            }
        )
    return rows


def read_gyrodvd_frame(video, index):
    """One GyroVD-Syn blurry/sharp pair (1-based index) in V1's camera conventions.

    Returns linear portrait RGB float32 images, gyro rates (IMU frame, rad/s) with
    times in seconds, and the exposure window [first start, last end] on the same clock.
    Integer nanoseconds are reduced by the first gyro timestamp before conversion.
    """
    video = Path(video)

    def frame(folder, suffix):
        paths = sorted(p for p in listing((video / folder).glob(f"{index:06d}_*_{suffix}.png")))
        if len(paths) != 1:
            raise ValueError(f"expected one {folder} frame {index:06d}")
        return paths[0]

    blur_path, sharp_path = frame("blur", "blur"), frame("gt", "gt")
    fields = blur_path.name.split("_")
    start_ns, end_ns = int(fields[1]), int(fields[3])
    rows = [line.split(",") for line in (video / "meta_info/gyro.csv").read_text().split()]
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("gyro.csv rows must be wx, wy, wz, timestamp_ns")
    stamps = np.array([int(float(row[3])) for row in rows], dtype=np.int64)
    rates = np.array([[float(v) for v in row[:3]] for row in rows])
    if not np.isfinite(rates).all() or not (np.diff(stamps) > 0).all():
        raise ValueError("require finite rates and increasing timestamps")
    origin = int(stamps[0])

    def linear(path):
        image = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255
        return np.ascontiguousarray(np.rot90(image, k=-1)) ** V1_GAMMA

    return {
        "blur": linear(blur_path),
        "sharp": linear(sharp_path),
        "times": (stamps - origin) * 1e-9,
        "rates": rates,
        "start": (start_ns - origin) * 1e-9,
        "end": (end_ns - origin) * 1e-9,
        "name": blur_path.name,
    }
