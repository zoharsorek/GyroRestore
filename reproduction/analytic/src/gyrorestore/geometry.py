"""Differentiable rotational geometry with explicit body-rate conventions."""

import math

import torch
from torch import Tensor


def rotation_vector(vector: Tensor) -> Tensor:
    """Rodrigues exponential with a smooth small-angle polynomial branch."""
    if vector.shape != (3,) or not vector.is_floating_point() or not vector.isfinite().all():
        raise ValueError("rotation vector must have three finite floating-point entries")
    x, y, z = vector.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    squared = vector.square().sum()
    angle = squared.clamp_min(1e-6).sqrt()
    sine = torch.where(
        squared < 1e-6, 1 - squared / 6 + squared.square() / 120, angle.sin() / angle
    )
    cosine = torch.where(
        squared < 1e-6,
        0.5 - squared / 24 + squared.square() / 720,
        0.5 * torch.sinc(angle / (2 * torch.pi)).square(),
    )
    return (
        torch.eye(3, dtype=vector.dtype, device=vector.device)
        + sine * skew
        + cosine * (skew @ skew)
    )


def exposure_homographies(
    times: Tensor,
    gyro: Tensor,
    intrinsics: Tensor,
    start: float,
    end: float,
    *,
    samples: int = 16,
    camera_from_imu: Tensor | None = None,
    nuisance: Tensor | None = None,
    translation: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return reference-image sampling homographies and exposure weights.

    Nuisance order: clock offset, three gyro biases, three extrinsic corrections.
    The offset shifts camera exposure times into the IMU clock. Gyro interpolation
    is linear; each interval integrates its mean body rate using an SO(3) step.

    `translation` is w = v / d (1/s): constant camera velocity in the reference camera
    frame over the depth of a fronto-parallel plane (Protocol 015). The camera at time t
    sits at c = (t - t_mid) v, and the exact plane-induced map from observation to
    reference rays is (I + (t - t_mid) w n^T / (1 - (t - t_mid) w_z)) R_rel, n = (0, 0, 1).
    """
    if times.ndim != 1 or times.numel() < 2 or gyro.shape != (times.numel(), 3):
        raise ValueError("expected N times and N x 3 gyro rates, N >= 2")
    if any(t.dtype != times.dtype or t.device != times.device for t in (gyro, intrinsics)):
        raise ValueError("geometry tensors must share dtype and device")
    if not times.is_floating_point() or not all(t.isfinite().all() for t in (times, gyro)):
        raise ValueError("times and gyro must be finite floating-point tensors")
    if not (times[1:] > times[:-1]).all() or not end > start or samples < 2:
        raise ValueError("times/exposure must increase and samples must be >= 2")
    if intrinsics.shape != (3, 3) or not intrinsics.isfinite().all():
        raise ValueError("intrinsics must be a finite 3 x 3 matrix")
    if abs(torch.linalg.det(intrinsics).item()) < 1e-12:
        raise ValueError("intrinsics must be invertible")
    identity = torch.eye(3, dtype=times.dtype, device=times.device)
    alignment = identity if camera_from_imu is None else camera_from_imu
    if (
        alignment.shape != (3, 3)
        or alignment.dtype != times.dtype
        or alignment.device != times.device
    ):
        raise ValueError("alignment must be 3 x 3 with matching dtype and device")
    if not torch.allclose(alignment.T @ alignment, identity, atol=1e-6) or not torch.allclose(
        torch.linalg.det(alignment), times.new_tensor(1), atol=1e-6
    ):
        raise ValueError("alignment must be a proper rotation")
    phi = times.new_zeros(7) if nuisance is None else nuisance
    if phi.shape != (7,) or phi.dtype != times.dtype or phi.device != times.device:
        raise ValueError("nuisance must have seven entries with matching dtype and device")
    if not phi.isfinite().all():
        raise ValueError("nuisance must be finite")
    w = times.new_zeros(3) if translation is None else translation
    if w.shape != (3,) or w.dtype != times.dtype or w.device != times.device:
        raise ValueError("translation must have three entries with matching dtype and device")
    if not w.isfinite().all():
        raise ValueError("translation must be finite")
    query = torch.linspace(start, end, samples, dtype=times.dtype, device=times.device) + phi[0]
    midpoint = (query[0] + query[-1]) / 2
    if query[0] < times[0] or query[-1] > times[-1]:
        raise ValueError("IMU samples do not bracket the exposure")
    # Integrate only the bracketed window, preserving every physical sample interval.
    lo = max(int(torch.searchsorted(times, query[0]).item()) - 1, 0)
    hi = min(int(torch.searchsorted(times, query[-1]).item()) + 1, times.numel())
    t = times[lo:hi]
    rates = (gyro[lo:hi] - phi[1:4]) @ (rotation_vector(phi[4:]) @ alignment).T
    poses = [identity]
    for i in range(t.numel() - 1):
        poses.append(poses[-1] @ rotation_vector((rates[i] + rates[i + 1]) * (t[i + 1] - t[i]) / 2))
    poses = torch.stack(poses)

    def pose_at(value: Tensor) -> Tensor:
        index = torch.searchsorted(t, value, right=True).clamp(1, t.numel() - 1) - 1
        dt = value - t[index]
        slope = (rates[index + 1] - rates[index]) / (t[index + 1] - t[index])
        return poses[index] @ rotation_vector(rates[index] * dt + slope * dt.square() / 2)

    reference = pose_at(midpoint)
    inverse_k = torch.linalg.inv(intrinsics)
    normal = times.new_tensor([0.0, 0.0, 1.0])

    def plane(value: Tensor) -> Tensor:
        tau = value - midpoint
        return identity + tau * torch.outer(w, normal) / (1 - tau * w[2])

    homographies = torch.stack(
        [intrinsics @ plane(value) @ reference.T @ pose_at(value) @ inverse_k for value in query]
    )
    weights = times.new_ones(samples)
    weights[0] = weights[-1] = 0.5
    return homographies, weights / weights.sum()


def pose_count(
    times: Tensor,
    gyro: Tensor,
    intrinsics: Tensor,
    start: float,
    end: float,
    shape: tuple[int, int],
    *,
    spacing: float = 2.0,
    quantile: float = 0.95,
    minimum: int = 9,
    probe: int = 65,
    grid: int = 9,
    **calibration,
) -> int:
    """Odd pose count placing samples `spacing` px apart along the `quantile` pixel path.

    Zero-shot: uses only the gyro, intrinsics and exposure (plus any calibration keywords
    of exposure_homographies), never a released motion field or dataset convention. A
    probe path is projected at a grid x grid lattice spanning the image; the quantile over
    lattice points of the distance swept sizes the count, so edge pixels, which travel
    furthest under rotation, are sampled at the requested spacing rather than the mean.
    """
    if not math.isfinite(spacing) or spacing <= 0 or not 0 < quantile <= 1:
        raise ValueError("spacing must be positive and quantile in (0, 1]")
    if minimum < 1 or probe < 2 or grid < 2:
        raise ValueError("minimum, probe and grid must be positive (probe, grid >= 2)")
    homographies, _ = exposure_homographies(
        times, gyro, intrinsics, start, end, samples=probe, **calibration
    )
    h, w = shape
    y, x = torch.meshgrid(
        torch.linspace(0, h - 1, grid, dtype=times.dtype),
        torch.linspace(0, w - 1, grid, dtype=times.dtype),
        indexing="ij",
    )
    points = torch.stack((x.ravel(), y.ravel(), torch.ones_like(x.ravel())))
    projected = homographies @ points
    path = projected[:, :2] / projected[:, 2:]
    swept = (path[1:] - path[:-1]).norm(dim=1).sum(dim=0)
    count = max(int(round(float(torch.quantile(swept, quantile)) / spacing)) + 1, minimum)
    return count if count % 2 else count + 1
