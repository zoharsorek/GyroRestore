"""Camera calibration and released field generator for the paper experiments."""

import ast
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gyrorestore.initializer import VENDOR, verified_source

V1_K = np.array([[1356.7, 0, 541.6], [0, 1356.7, 965.49], [0, 0, 1]])
V1_CAMERA_FROM_IMU = np.diag([1.0, -1.0, -1.0])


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

    def calibrated_homography(rotation):
        h = k @ rotation @ np.linalg.inv(k)

        return h

    namespace["compute_homography"] = calibrated_homography
    with TemporaryDirectory() as directory:
        folder = Path(directory) / "test/camera_motion_field"
        folder.mkdir(parents=True)
        namespace["generate_camera_motion_field"]("field", "test", directory)
        vectors = np.load(folder / "field.npy", allow_pickle=False)
    if not np.isfinite(vectors).all():
        raise ValueError("motion projects through the camera plane")
    return vectors
