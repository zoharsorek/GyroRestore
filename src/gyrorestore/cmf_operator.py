"""Recover validated point homographies from a released, geometric CMF."""

import numpy as np

from gyrorestore.motion_field import MotionField


def decode(vectors, *, tolerance=0.001):
    """Fit normalized projective maps; reject fields that cannot represent camera poses.

    The first four increments run toward the midpoint; the final four run away.
    Validate every half-grid point, not only the fixed fitting grid.
    """
    field = np.asarray(vectors, dtype=np.float64)
    if (
        field.ndim != 3
        or field.shape[-1] != 16
        or min(field.shape[:2]) < 4
        or not np.isfinite(field).all()
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("require a finite H/2 x W/2 x 16 CMF and positive tolerance")
    h, w = field.shape[:2]
    y, x = np.mgrid[:h, :w] * 2
    source = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3).astype(np.float64)
    increments = field.reshape(h * w, 8, 2)
    offsets = np.concatenate((np.zeros((h * w, 1, 2)), increments.cumsum(1)), axis=1)
    offsets -= offsets[:, 4:5].copy()
    scale = np.array([[1 / w, 0, -1], [0, 1 / h, -1], [0, 0, 1]])
    points = source @ scale.T
    iy = np.unique(np.linspace(0, h - 1, min(h, 12)).astype(int))
    ix = np.unique(np.linspace(0, w - 1, min(w, 20)).astype(int))
    selected = (iy[:, None] * w + ix).ravel()
    a, b = points[selected, :2].T
    poses, errors = [], []
    for index in range(9):
        target = source.copy()
        target[:, :2] += offsets[:, index]
        u, v = (target @ scale.T)[selected, :2].T
        zero, one = np.zeros_like(a), np.ones_like(a)
        matrix = np.concatenate(
            (
                np.stack((a, b, one, zero, zero, zero, -u * a, -u * b), axis=1),
                np.stack((zero, zero, zero, a, b, one, -v * a, -v * b), axis=1),
            )
        )
        solution = np.linalg.lstsq(matrix, np.concatenate((u, v)), rcond=None)[0]
        pose = np.linalg.inv(scale) @ np.append(solution, 1).reshape(3, 3) @ scale
        projected = source @ pose.T
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - target[:, :2], axis=1)
        if not np.isfinite(error).all() or error.max() > tolerance:
            raise ValueError("CMF fails the projective reprojection tolerance")
        poses.append(pose / pose[2, 2])
        errors.append(float(error.max()))
    return MotionField(field.astype(np.float32), np.stack(poses), (h * 2, w * 2)), errors


def uniform(point_poses, shape):
    """Use the midpoint pixel's point trajectory everywhere: a uniform-blur control."""
    poses = np.asarray(point_poses)
    center = np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2, 1])
    projected = poses @ center
    result = np.broadcast_to(np.eye(3), poses.shape).copy()
    result[:, :2, 2] = projected[:, :2] / projected[:, 2:] - center[:2]
    return result
