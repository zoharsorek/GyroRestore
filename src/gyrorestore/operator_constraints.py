"""Pixel-unit trust penalties for ordered gyro trajectories and exposure weights."""

import torch
from torch.nn import functional as F


def displacement_penalty(poses, reference, alpha, masses, shape, grid=17):
    """Return geometry and exposure-transport costs in squared image pixels.

    Reference is a detached nominal gyro trajectory, not ground truth. Sample a
    fixed grid spanning the whole image, including corners. Geometry uses nominal
    temporal mass, so PMA cannot hide a moved pose by assigning it zero weight.
    Exposure cost is squared 1-D transport along the nominal polyline's arc
    length: sum |CDF(alpha)-CDF(masses)| * segment_length. It is conservative
    relative to Euclidean transport on self-intersecting paths, not centroid drift.
    Alpha has shape Q x H x W. No mask or grid adapts to predicted corrections.
    """
    if grid < 2 or poses.shape != reference.shape or poses.shape[1:] != (3, 3):
        raise ValueError("require matching Q x 3 x 3 poses and grid >= 2")
    if alpha.shape != (len(poses), *shape) or masses.shape != (len(poses),):
        raise ValueError("weights must match the trajectory and image shape")
    h, w = shape
    ref = reference.detach().to(poses)
    mass = masses.detach().to(poses)
    a = alpha.to(device=poses.device).to(dtype=poses.dtype)
    if (mass < 0).any() or not torch.allclose(mass.sum(), mass.new_tensor(1.0)):
        raise ValueError("nominal exposure masses must be a probability distribution")
    if (a < 0).any() or not torch.allclose(a.sum(0), torch.ones_like(a[0]), atol=1e-5):
        raise ValueError("exposure weights must be normalized and nonnegative")
    yy, xx = torch.meshgrid(
        torch.linspace(0, h - 1, grid, device=poses.device, dtype=poses.dtype),
        torch.linspace(0, w - 1, grid, device=poses.device, dtype=poses.dtype),
        indexing="ij",
    )
    p = torch.stack((xx.flatten(), yy.flatten(), torch.ones_like(xx).flatten()))
    points = []
    for hs in (poses, ref):
        q = hs @ p
        if not q.isfinite().all() or (q[:, 2] <= 1e-8).any():
            raise ValueError("trajectory projects behind camera or is nonfinite")
        points.append(q[:, :2] / q[:, 2:])
    current, nominal = points
    squared = (current - nominal).square().sum(1)
    geometry = (mass[:, None] * squared).sum(0).mean()
    sample_grid = torch.stack((2 * xx / (w - 1) - 1, 2 * yy / (h - 1) - 1), -1)[None]
    sampled = F.grid_sample(a[None], sample_grid, align_corners=True)[0].flatten(1)
    cdf = (sampled - mass[:, None]).cumsum(0)[:-1]
    lengths = (nominal[1:] - nominal[:-1]).norm(dim=1)
    transport = (cdf.abs() * lengths).sum(0)
    return dict(
        geometry_px2=geometry,
        exposure_px2=transport.square().mean(),
        max_geometry_px=squared.max().sqrt(),
        mean_exposure_px=transport.mean(),
    )
