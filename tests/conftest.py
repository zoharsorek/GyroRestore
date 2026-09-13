import math

import pytest
import torch


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(17)


def dense_blur(homographies, weights, shape, mask):
    """Independent scalar reference: no production interpolation or adjoint calls."""
    h, w = shape
    matrix = torch.zeros(h * w, h * w, dtype=homographies.dtype)
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            for pose, weight in zip(homographies.tolist(), weights.tolist(), strict=True):
                z = pose[2][0] * x + pose[2][1] * y + pose[2][2]
                if z <= 1e-8:
                    continue
                u = (pose[0][0] * x + pose[0][1] * y + pose[0][2]) / z
                v = (pose[1][0] * x + pose[1][1] * y + pose[1][2]) / z
                left, top = math.floor(u), math.floor(v)
                for iy in (top, top + 1):
                    for ix in (left, left + 1):
                        if 0 <= ix < w and 0 <= iy < h:
                            matrix[y * w + x, iy * w + ix] += (
                                weight * (1 - abs(u - ix)) * (1 - abs(v - iy))
                            )
    return matrix


@pytest.fixture
def motion_case():
    from gyrorestore.operator import MotionBlur

    poses = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([-0.6, 0.1, 0.8])
    poses[:, 1, 2] = torch.tensor([0.2, -0.3, 0.4])
    poses[2, 2, 0] = 0.005
    weights = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    return MotionBlur(poses, weights, (5, 6))
