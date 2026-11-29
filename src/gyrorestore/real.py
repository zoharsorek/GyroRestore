"""Samsung S22 real capture conventions for the prepared benchmark."""

import numpy as np
import torch

from .geometry import exposure_homographies, pose_count

K_S22 = np.array([[3182.5918, 0, 1458.68721], [0, 3179.29832, 2114.25739], [0, 0, 1]])
AXES = np.diag([1.0, -1.0, -1.0])


def _gdn_angles(meta):
    """Time-scale the S22 rate samples from which GDN selects eight angular increments."""
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    raw = torch.tensor(meta["raw_rates"], dtype=torch.float32)
    x, y, z = -raw[:, 0], raw[:, 1], -raw[:, 2]
    index = torch.tensor([0, 2, 4, 6, 8, 0, 2, 4, 6, 8])
    # The upstream real-camera script evaluates the time-scaled angles in float64.
    # Its rotation matrices, projected coordinates and network inputs are float32.
    coeff = (t[1:] - t[:-1]) * (10 / 8) * 1e-9
    return tuple((v[:-1] + (v[1:] - v[:-1]) / 8 * index) * coeff for v in (x, y, z))


def b6_field(meta, device):
    """The released real-camera GDN field, computed on CPU and moved to the caller's device."""
    ax, ay, az = _gdn_angles(meta)
    k = torch.tensor(K_S22, dtype=torch.float32)

    def rotations(a, b, c):
        def pick(f, v):
            return torch.cat([f(v)[0:4], f(v)[5:9]])

        sx, cx, sy, cy, sz, cz = (pick(f, v) for v in (a, b, c) for f in (torch.sin, torch.cos))
        rx, ry, rz = (torch.zeros(8, 3, 3) for _ in range(3))
        rx[:, 0, 0], rx[:, 1, 1], rx[:, 1, 2], rx[:, 2, 1], rx[:, 2, 2] = 1, cx, -sx, sx, cx
        ry[:, 0, 0], ry[:, 0, 2], ry[:, 1, 1], ry[:, 2, 0], ry[:, 2, 2] = cy, sy, 1, -sy, cy
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = cz, sz, -sz, cz, 1
        return torch.einsum("ijk, ikl, ilm -> ijm", rx, ry, rz)

    def hom(r):
        return k @ r @ torch.linalg.inv(k)

    rs = rotations(ax, ay, az)
    grid = np.mgrid[0:4000:8, 0:3040:8][::-1].transpose(1, 2, 0)
    cv = torch.tensor(
        np.concatenate([grid, np.ones(grid.shape[:2] + (1,))], -1), dtype=torch.float32
    )

    def disp(h):
        e = torch.einsum("ij, klj -> kli", h, cv)
        return (e / e[:, :, -1:])[:, :, :2] - cv[:, :, :2]

    r, pro = torch.eye(3), []
    for i in range(len(rs) // 2, len(rs)):
        r = rs[i] @ r
        pro.append(disp(hom(r)))
    r, pre = torch.eye(3), []
    for i in range(len(rs) // 2 - 1, -1, -1):
        r = r @ rs[i]
        pre.insert(0, disp(torch.linalg.inv(hom(r))))
    cmf = torch.cat(pre + pro, 2)
    for i in range(7, 4, -1):
        cmf[:, :, i * 2 : i * 2 + 2] -= cmf[:, :, i * 2 - 2 : i * 2]
    for j in range(0, 3):
        cmf[:, :, j * 2 : j * 2 + 2] -= cmf[:, :, j * 2 + 2 : j * 2 + 4]
    cmf[:, :, 0:8] = -cmf[:, :, 0:8]
    return (cmf / 4).permute(2, 0, 1).contiguous().to(device)


def geometry(meta):
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    t = (t - t[0]) * 1e-9
    rates = torch.tensor(meta["raw_rates"], dtype=torch.float64)
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4
    kw = dict(camera_from_imu=torch.tensor(AXES, dtype=torch.float64))
    n = pose_count(t, rates, k, 0.0, float(t[-1]), (1000, 760), **kw)
    h, w = exposure_homographies(t, rates, k, 0.0, float(t[-1]), samples=n, **kw)
    return h, w, n
