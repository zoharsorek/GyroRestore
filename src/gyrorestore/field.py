import numpy as np


def decode(vectors, *, tolerance=0.001):
    """Recover nine point homographies from an H/2 × W/2 × 16 field.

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
    return np.stack(poses)
