"""Thin adapter around the released eight-vector gyro embedding, retaining its poses."""

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from gyrorestore.gyrodeblur import VENDOR, verified_source
from gyrorestore.operator import MotionBlur


@dataclass(frozen=True)
class MotionField:
    """Half-resolution HWC vectors and nine midpoint-to-time point-motion homographies."""

    vectors: np.ndarray
    point_homographies: np.ndarray
    shape: tuple[int, int]

    def operator(self):
        """Inverse point motion samples sharp radiance; trapezoidal exposure integration."""
        weights = torch.ones(9, dtype=torch.float32)
        weights[[0, -1]] = 0.5
        return MotionBlur(
            torch.from_numpy(np.linalg.inv(self.point_homographies)).float(),
            weights / weights.sum(),
            self.shape,
        )


def generate(timestamps_ns, gyro_camera, intrinsics, shape):
    """Apply the original generator to exactly 11 samples (rad/s, integer ns).

    Intrinsics refer to the supplied image/crop. Only the starting-index placeholder,
    camera matrix and image grid are supplied by this adapter. Source files stay intact.
    """
    times, rates, k = np.asarray(timestamps_ns), np.asarray(gyro_camera), np.asarray(intrinsics)
    if (
        times.shape != (11,)
        or not np.issubdtype(times.dtype, np.integer)
        or not (times[1:] > times[:-1]).all()
        or rates.shape != (11, 3)
        or not np.isfinite(rates).all()
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or abs(np.linalg.det(k)) < 1e-12
        or len(shape) != 2
        or any(not isinstance(n, (int, np.integer)) or n < 2 or n % 2 for n in shape)
    ):
        raise ValueError(
            "require 11 increasing integer timestamps, finite rates/K, even image shape"
        )
    source = verified_source("generate_camera_motion_field.py")
    source = source.replace("starting_point = ...", "starting_point = 0")
    definitions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    y, x = np.mgrid[0 : shape[0] : 2, 0 : shape[1] : 2]
    namespace = {
        "np": np,
        "os": os,
        "einsum": np.einsum,
        "timestamp": times - times[0],
        "ang_vel_x": rates[:, 0],
        "ang_vel_y": rates[:, 1],
        "ang_vel_z": rates[:, 2],
        "center_vectors": np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float64),
    }
    exec(
        compile(
            ast.Module(body=definitions, type_ignores=[]),
            str(VENDOR / "generate_camera_motion_field.py"),
            "exec",
        ),
        namespace,
    )
    homographies = []

    def calibrated_homography(rotation):
        h = k @ rotation @ np.linalg.inv(k)
        homographies.append(h)
        return h

    namespace["compute_homography"] = calibrated_homography
    with TemporaryDirectory() as directory:
        folder = Path(directory) / "test/camera_motion_field"
        folder.mkdir(parents=True)
        namespace["generate_camera_motion_field"]("field", "test", directory)
        vectors = np.load(folder / "field.npy", allow_pickle=False)
    points = np.stack(
        [*[np.linalg.inv(h) for h in homographies[4:][::-1]], np.eye(3), *homographies[:4]]
    )
    if not np.isfinite(vectors).all():
        raise ValueError("motion projects through the camera plane")
    return MotionField(vectors, points, tuple(int(n) for n in shape))


def from_exposure(times_s, gyro_camera, intrinsics, shape, start, end):
    """Declared adaptation: linearly resample a bracketed exposure to 11 uniform samples.

    Resampling adds no measured information. Upstream's eight-increment scheme then
    applies unchanged; calibration and maximum IMU gaps must be checked by the caller.
    """
    times, rates = np.asarray(times_s), np.asarray(gyro_camera)
    if (
        times.ndim != 1
        or len(times) < 2
        or rates.shape != (len(times), 3)
        or not np.isfinite(times).all()
        or not np.isfinite(rates).all()
        or not (times[1:] > times[:-1]).all()
        or not end > start
        or start < times[0]
        or end > times[-1]
    ):
        raise ValueError("finite increasing IMU samples must bracket the exposure")
    query = np.linspace(0, end - start, 11)
    values = np.stack([np.interp(query, times - start, rates[:, i]) for i in range(3)], axis=-1)
    return generate(np.rint(query * 1e9).astype(np.int64), values, intrinsics, shape)
