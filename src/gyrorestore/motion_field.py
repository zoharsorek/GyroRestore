"""Thin adapter around the released eight-vector gyro embedding, retaining its poses."""

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from gyrorestore.gyrodeblur import VENDOR, verified_source
from gyrorestore.operator import MotionBlur


@dataclass(frozen=True)
class MotionField:
    """Half-resolution HWC vectors and nine midpoint-to-time point-motion homographies."""

    vectors: np.ndarray
    point_homographies: np.ndarray
    shape: tuple[int, int]

    def path_length(self) -> float:
        """MEAN arc length travelled per grid point, in pixels.

        A mean, not a bound: under rotation the periphery travels furthest, and on real
        fields the worst-travelling point runs 1.1x to 1.35x the mean. A spacing derived
        from this is therefore a mean spacing, and the coarsest-sampled points sit
        proportionally further apart. Size on a high quantile instead if a per-point
        guarantee is ever needed; on measured cases that costs 8-34% more poses.

        The stored vectors are consecutive displacement increments, so the distance a
        point sweeps is the sum of their magnitudes - not the spread about the mean,
        which `MotionBlur.blur_magnitude` reports and which does not determine sampling
        adequacy. Computable from gyro alone, so a caller can size an operator without
        a sharp reference.
        """
        grid = np.asarray(self.vectors, dtype=np.float64)
        increments = grid.reshape(grid.shape[0] * grid.shape[1], 8, 2)
        return float(np.linalg.norm(increments, axis=-1).sum(axis=-1).mean())

    def pose_count(self, spacing: float) -> int:
        """Odd pose count placing samples `spacing` pixels apart along the MEAN path.

        Never below the nine the released field carries, so a denser request cannot
        silently coarsen an existing operator. The count is forced odd for two reasons:
        the released convention is nine midpoint-referenced poses, and spherical
        interpolation reproduces the midpoint exactly only when a knot falls at the
        centre, which an odd count guarantees.
        """
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("spacing must be a positive finite pixel distance")
        count = int(round(self.path_length() / spacing)) + 1
        count = max(count, 9)
        return count if count % 2 else count + 1

    def operator(self, *, spacing: float | None = None, intrinsics=None) -> MotionBlur:
        """Inverse point motion samples sharp radiance; trapezoidal exposure integration.

        Default is the nine released poses, unchanged: every frozen report was produced
        at nine, and silently resampling would break their reproducibility from current
        code. Pass `spacing` to place samples a fixed pixel distance apart along the
        path instead, which requires `intrinsics` because the poses are K R K^-1 and the
        rotations cannot be recovered without K. A decoded CMF does not carry K, so the
        caller supplies it.
        """
        if spacing is None:
            poses = self.point_homographies
        elif intrinsics is None:
            raise ValueError("resampling to a spacing requires the camera intrinsics")
        else:
            poses = resample(self.point_homographies, self.pose_count(spacing), intrinsics)
        weights = torch.ones(len(poses), dtype=torch.float32)
        weights[[0, -1]] = 0.5
        return MotionBlur(
            torch.from_numpy(np.linalg.inv(poses)).float(),
            weights / weights.sum(),
            self.shape,
        )


def resample(point_poses, count, intrinsics):
    """Spherical interpolation defines a continuous path through the supplied rotations."""
    if count < 3 or count % 2 != 1:
        raise ValueError("require an odd pose count >=3")
    rotations = np.linalg.inv(intrinsics) @ point_poses @ intrinsics
    interpolator = Slerp(np.linspace(0, 1, len(rotations)), Rotation.from_matrix(rotations))
    return (
        intrinsics @ interpolator(np.linspace(0, 1, count)).as_matrix() @ np.linalg.inv(intrinsics)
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


def encode(point_homographies, shape):
    """Nine midpoint-to-time point homographies -> the released H/2 x W/2 x 16 increments."""
    poses = np.asarray(point_homographies, dtype=np.float64)
    if poses.shape != (9, 3, 3) or len(shape) != 2 or any(n % 2 for n in shape):
        raise ValueError("require 9 homographies and an even image shape")
    y, x = np.mgrid[0 : shape[0] : 2, 0 : shape[1] : 2]
    source = np.stack((x, y, np.ones_like(x)), -1).astype(np.float64)
    moved = np.einsum("kij,hwj->khwi", poses, source)
    points = moved[..., :2] / moved[..., 2:]
    return np.concatenate([points[k + 1] - points[k] for k in range(8)], -1).astype(np.float32)


def decode(vectors, *, tolerance=0.001):
    """Released H/2 x W/2 x 16 field -> MotionField with its nine point homographies.

    The projective fit of the former cmf audit (and 019 §10 (a')); a field that is not
    camera-projective within `tolerance` px at every half-grid point is rejected.
    """
    field = np.asarray(vectors, dtype=np.float64)
    if field.ndim != 3 or field.shape[-1] != 16 or min(field.shape[:2]) < 4:
        raise ValueError("require a finite H/2 x W/2 x 16 field")
    h, w = field.shape[:2]
    y, x = np.mgrid[:h, :w] * 2
    source = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3).astype(np.float64)
    offsets = np.concatenate((np.zeros((h * w, 1, 2)), field.reshape(h * w, 8, 2).cumsum(1)), 1)
    offsets -= offsets[:, 4:5].copy()
    scale = np.array([[1 / w, 0, -1], [0, 1 / h, -1], [0, 0, 1]])
    points = source @ scale.T
    iy = np.unique(np.linspace(0, h - 1, min(h, 12)).astype(int))
    ix = np.unique(np.linspace(0, w - 1, min(w, 20)).astype(int))
    selected = (iy[:, None] * w + ix).ravel()
    a, b = points[selected, :2].T
    zero, one = np.zeros_like(a), np.ones_like(a)
    poses = []
    for index in range(9):
        target = source.copy()
        target[:, :2] += offsets[:, index]
        u, v = (target @ scale.T)[selected, :2].T
        rows = np.concatenate(
            (
                np.stack((a, b, one, zero, zero, zero, -u * a, -u * b), axis=1),
                np.stack((zero, zero, zero, a, b, one, -v * a, -v * b), axis=1),
            )
        )
        solution = np.linalg.lstsq(rows, np.concatenate((u, v)), rcond=None)[0]
        pose = np.linalg.inv(scale) @ np.append(solution, 1).reshape(3, 3) @ scale
        projected = source @ pose.T
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - target[:, :2], axis=1)
        if not np.isfinite(error).all() or error.max() > tolerance:
            raise ValueError("field fails the projective reprojection tolerance")
        poses.append(pose / pose[2, 2])
    return MotionField(field.astype(np.float32), np.stack(poses), (h * 2, w * 2))
