"""Fused 81-pose forward and adjoint for inference on Apple silicon."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pywt
import torch
from scipy.ndimage import maximum_filter
from torch.nn import functional as F


def smooth(x, sigma):
    r = round(4 * sigma)
    u = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (u / sigma) ** 2)
    k = k / k.sum()
    n = x.shape[0]
    px = torch.cat((x[..., :r].flip((-1,)), x, x[..., -r:].flip((-1,))), dim=-1)
    v = F.conv2d(px[None], k.view(1, 1, 1, -1).expand(n, 1, 1, -1), groups=n)
    py = torch.cat((v[:, :, :r].flip((-2,)), v, v[:, :, -r:].flip((-2,))), dim=-2)
    return F.conv2d(py, k.view(1, 1, -1, 1).expand(n, 1, -1, 1), groups=n)[0]


@lru_cache(maxsize=1)
def library():
    return torch.mps.compile_shader(Path(__file__).with_name("exposure.metal").read_text())


def render(init, geometry):
    h, w = init.shape[-2:]
    q = len(geometry)
    device = init.device
    poses = torch.as_tensor(geometry, dtype=torch.float32, device=device).contiguous()
    weights = init.new_full((q,), 1 / (q - 1))
    weights[[0, -1]] *= 0.5
    dims = torch.tensor([h, w, q], dtype=torch.int32, device=device)
    blurred = torch.empty((3, h, w), dtype=torch.float32, device=device)
    valid = torch.empty((h, w), dtype=torch.uint8, device=device)
    library().expose(init.contiguous(), poses, weights, dims, blurred, valid, threads=h * w)
    return blurred, valid, (poses, weights, dims)


def transpose(residual, mask, ctx):
    h, w = mask.shape
    total = residual.new_zeros((4, h, w))
    library().transpose_score(
        residual.contiguous(), mask.to(torch.uint8).contiguous(), *ctx, total, threads=h * w
    )
    return total


def update(y, init, image, geometry, weights, *, render_fn=render, transpose_fn=transpose):
    blurred, valid, ctx = render_fn(init, geometry)
    saturated = maximum_filter(image.max(-1) >= 250, size=7, mode="constant")
    use = valid.bool() & ~torch.from_numpy(saturated).to(y.device)
    sigma = max(0.005, sparse_sigma(image.astype("f") / 255, use.cpu().numpy()))
    innovation = y - blurred
    total = transpose_fn(innovation.clamp(-2 * sigma, 2 * sigma), use, ctx)
    s = total[:3] / total[3:].clamp_min(0.2)
    mid = smooth(s, 1.25)
    low = smooth(s, 4)
    detail = init - smooth(init, 1.25)
    idx = (
        (smooth(detail.abs(), 2).mean(0) > 0.012).long()
        + 2 * (init.mean(0) > 0.55)
        + 4 * (smooth(innovation.abs(), 2).mean(0) > max(0.008, 0.7 * sigma))
        + 8 * (smooth(detail * (s - mid), 2).mean(0) > 0)
    )
    gain = torch.as_tensor(weights, device=y.device)
    delta = (s - mid) * gain[idx, 0] + (mid - low) * gain[idx, 1] + low * gain[idx, 2]
    restored = (init + delta).clamp(0, 1)
    return restored, s


def verified_points(field):
    """Match the released-field decoder's projective least-squares fit and check every vector on MPS."""
    from .field import decode

    h, w = field.shape[:2]
    iy = np.unique(np.linspace(0, h - 1, min(h, 12)).astype(int))
    ix = np.unique(np.linspace(0, w - 1, min(w, 20)).astype(int))
    y, x = np.meshgrid(2 * iy, 2 * ix, indexing="ij")
    x = x.ravel()
    y = y.ravel()
    vectors = np.asarray(field[iy[:, None], ix], dtype=np.float64).reshape(-1, 8, 2)
    offsets = np.concatenate((np.zeros((len(x), 1, 2)), vectors.cumsum(1)), 1)
    offsets -= offsets[:, 4:5].copy()
    if not np.isfinite(offsets).all():
        raise ValueError("nonfinite motion field")
    src = np.column_stack((x, y, np.ones(len(x))))
    scale = np.array([[1 / w, 0, -1], [0, 1 / h, -1], [0, 0, 1]])
    a, b = (src @ scale.T)[:, :2].T
    zero = np.zeros_like(a)
    one = np.ones_like(a)
    poses = []
    for index in range(9):
        dst = src.copy()
        dst[:, :2] += offsets[:, index]
        u, v = (dst @ scale.T)[:, :2].T
        A = np.concatenate(
            (
                np.stack((a, b, one, zero, zero, zero, -u * a, -u * b), 1),
                np.stack((zero, zero, zero, a, b, one, -v * a, -v * b), 1),
            )
        )
        vec = np.linalg.lstsq(A, np.r_[u, v], rcond=None)[0]
        P = np.linalg.inv(scale) @ np.r_[vec, 1].reshape(3, 3) @ scale
        poses.append(P / P[2, 2])
    poses = np.stack(poses)
    f = torch.as_tensor(field, device="mps", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(f).all()):
        raise ValueError("nonfinite motion field")
    errs = torch.empty((h, w), device="mps")
    library().field_error(
        f,
        torch.as_tensor(poses, dtype=torch.float32, device="mps"),
        torch.tensor([h, w], device="mps", dtype=torch.int32),
        errs,
        threads=h * w,
    )
    # Use the reference float64 verifier for any borderline or nonfinite result.
    score = float(errs.max())
    if not np.isfinite(score) or score > (0.00075**2):
        return decode(field)
    return poses


@lru_cache(maxsize=8)
def footprints(h, w):
    from scipy.sparse import csr_matrix

    return csr_matrix(_detail_footprint(h).astype(np.uint8)), csr_matrix(
        _detail_footprint(w).astype(np.uint8)
    )


def sparse_sigma(image, mask):
    rows, cols = footprints(*mask.shape)
    usable = cols.dot(rows.dot(np.logical_not(mask).astype(np.uint8)).T).T == 0
    sigmas = []
    for c in range(3):
        detail = pywt.dwtn(np.asarray(image[:, :, c], dtype=np.float64), "db2")["dd"][usable]
        detail = detail[detail != 0]
        if detail.size:
            sigmas.append(np.median(np.abs(detail)) / 0.6744897501960817)
    # With no usable coefficients the caller applies the calibrated noise floor.
    return float(np.mean(sigmas)) if sigmas else 0.0


def _detail_footprint(n):
    """Boolean (coefficients x samples): which inputs reach each 1-D db2 detail coefficient."""
    return pywt.dwt(np.eye(n), "db2", axis=1)[1].T != 0
