import numpy as np
import torch
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from torch import Tensor

K = np.array([[2139.03493, 0, 640], [0, 2133.82853, 360], [0, 0, 1]])


def _generator_rotation(angles: Tensor) -> Tensor:
    """The vendored compute_rotation_matrix: Rx(−x) Ry(−y) Rz(z), batched over ... × 3."""
    x, y, z = (-angles[..., 0], -angles[..., 1], angles[..., 2])
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    m = lambda *e: torch.stack(e, -1).unflatten(-1, (3, 3))  # noqa: E731
    rx = m(one, zero, zero, zero, x.cos(), -x.sin(), zero, x.sin(), x.cos())
    ry = m(y.cos(), zero, y.sin(), zero, one, zero, -y.sin(), zero, y.cos())
    rz = m(z.cos(), z.sin(), zero, -z.sin(), z.cos(), zero, zero, zero, one)  # the source's signs
    return rx @ ry @ rz


def _compose(steps: Tensor) -> Tensor:
    """2n step rotations → 2n + 1 knots, identity in the middle (the generator's composition)."""
    n = len(steps) // 2
    eye = torch.eye(3, dtype=steps.dtype, device=steps.device)
    pro, r = [], eye
    for i in range(n, 2 * n):
        r = steps[i] @ r
        pro.append(r)
    pre, r = [], eye
    for i in range(n - 1, -1, -1):
        r = r @ steps[i]
        pre.append(r.transpose(-1, -2))
    return torch.stack([*pre[::-1], eye, *pro])


def knots(frame: Tensor, rates: Tensor) -> Tensor:
    """R1, S's render rule: 81 rotations (identity at sample 5, mid-exposure) from 11 timestamps and
    11×3 rates. Rates linear ×8 per interval; each of the 80 steps rotates by its left-edge rate ·
    Δt_i / 8 through the generator's Euler map. 019 §32 timing fix."""
    j = torch.arange(8, dtype=rates.dtype, device=rates.device)[:, None] / 8
    rate = rates[:-1, None] + (rates[1:] - rates[:-1])[:, None] * j  # 10 × 8 × 3
    dt = (frame[1:] - frame[:-1])[:, None, None] / 8
    return _compose(_generator_rotation((rate * dt).reshape(-1, 3)))


def corrected(h):
    k = K.astype(float)

    def camera(d):
        mat = k.copy()
        mat[:2, 2] += d
        return mat

    knots = h[::10].astype(float)
    knots /= np.cbrt(np.linalg.det(knots))[:, None, None]

    def objective(d):
        mat = camera(d)
        r = np.linalg.inv(mat) @ knots @ mat
        return (r.transpose(0, 2, 1) @ r - np.eye(3)).ravel()

    d = least_squares(objective, [0.0, 0.0], bounds=(-500, 500), x_scale=100.0, gtol=1e-13).x
    mat = camera(d)
    r = np.linalg.inv(mat) @ knots @ mat
    u, _, v = np.linalg.svd(r)
    rots = Slerp(np.linspace(0, 1, 9), Rotation.from_matrix(u @ v))(
        np.linspace(0, 1, 81)
    ).as_matrix()
    return k @ rots @ np.linalg.inv(k), d


Kinv = np.linalg.inv(K)

# Solve the eight known increments exactly under uniform sample spacing.
# Choose the unobserved components by minimum squared second difference of angular rate.
A = np.zeros((8, 11))
for j, k in enumerate((0, 1, 2, 3, 5, 6, 7, 8)):
    f = (k % 5) / 4
    A[j, k : k + 2] = [1 - f, f]
N = null_space(A)
D = np.diff(np.eye(11), n=2, axis=0)
inverse = (np.eye(11) - N @ np.linalg.pinv(D @ N) @ D) @ np.linalg.pinv(A)
np.testing.assert_allclose(A @ inverse, np.eye(8), atol=1e-12)


def retime(h):
    R = Rotation.from_matrix(Kinv @ h[::10] @ K).as_matrix().transpose(0, 2, 1)
    steps = R[1:] @ R[:-1].transpose(0, 2, 1)
    angles = -Rotation.from_matrix(steps).as_euler("XYZ") * 0.8
    rates = torch.from_numpy(inverse @ angles)
    reconstructed = knots(torch.arange(11, dtype=torch.float64), rates).numpy()
    return K @ reconstructed.transpose(0, 2, 1) @ Kinv
