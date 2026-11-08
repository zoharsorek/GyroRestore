"""Differentiable forward-blur supervision and directional patch spectral losses."""

import torch
from torch.nn import functional as F


def render_region(image, poses, alpha, box):
    """Sample full linear RGB image into (top,left,height,width), without boundary wrapping.

    Homographies map observation pixel centers to sharp-image sample coordinates.
    Alpha is normalized exposure mass per observation pixel. Returns the render and
    detached support valid under every pose; callers must use fixed scoring support.
    """
    top, left, height, width = box
    ih, iw = image.shape[-2:]
    if alpha.shape != (len(poses), ih, iw) or min(height, width, ih - 1, iw - 1) <= 0:
        raise ValueError("invalid image, exposure weights or region")
    ys, xs = torch.meshgrid(
        torch.arange(top, top + height, device=image.device, dtype=image.dtype),
        torch.arange(left, left + width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    pixels = torch.stack((xs, ys, torch.ones_like(xs))).flatten(1)
    result = image.new_zeros(image.shape[0], height, width)
    valid = torch.ones((height, width), dtype=torch.bool, device=image.device)
    for h, a in zip(poses, alpha, strict=True):
        q = h @ pixels
        x, y = q[0] / q[2], q[1] / q[2]
        valid = valid & ((x >= 0) & (x <= iw - 1) & (y >= 0) & (y <= ih - 1)).reshape(height, width)
        grid = torch.stack((2 * x / (iw - 1) - 1, 2 * y / (ih - 1) - 1), -1)
        warped = F.grid_sample(image[None], grid.reshape(1, height, width, 2), align_corners=True)[
            0
        ]
        result = result + warped * a[top : top + height, left : left + width]
    return result, valid.detach()


def patch_psd_loss(predicted, target, valid, sizes=(32, 64), floor=1e-4):
    """Mean log-power discrepancy on fully valid half-overlapping Hann patches.

    No directional averaging. Subtract each patch mean; spatial supervision retains
    brightness/phase constraints. Floor is in linear-image orthonormal FFT power
    units, fixed across arms. Reject empty support rather than inventing masked edges.
    """
    if predicted.shape != target.shape or valid.shape != predicted.shape[-2:] or floor <= 0:
        raise ValueError("mismatched image/mask shapes or nonpositive spectral floor")
    losses = []
    for size in sizes:
        if size < 2 or size > min(valid.shape):
            raise ValueError("patch size outside image")
        stride = size // 2
        keep = valid.unfold(0, size, stride).unfold(1, size, stride).flatten(-2).all(-1)
        if not keep.any():
            raise ValueError("no fully valid spectral patches")
        window = torch.hann_window(
            size, periodic=False, dtype=predicted.dtype, device=predicted.device
        )
        window = window[:, None] * window[None, :]
        window = window / window.square().mean().sqrt()

        def power(image, size=size, stride=stride, keep=keep, window=window):
            patches = image.unfold(1, size, stride).unfold(2, size, stride)[:, keep]
            patches = (patches - patches.mean((-2, -1), keepdim=True)) * window
            return torch.fft.fft2(patches, norm="ortho").abs().square()

        losses.append(
            (torch.log1p(power(predicted) / floor) - torch.log1p(power(target) / floor))
            .abs()
            .mean()
        )
    return torch.stack(losses).mean()
