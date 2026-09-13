"""Independent simulation diagnostics; these cannot certify camera calibration."""

import numpy as np
import torch
from scipy.integrate import solve_ivp

from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import parameter_modes


def reference_rotations(times, rates):
    """Independent adaptive matrix-ODE integration, not production SO(3) stepping."""

    def derivative(t, flat):
        x, y, z = rates(t)
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return (flat.reshape(3, 3) @ skew).ravel()

    solution = solve_ivp(
        derivative, (0, float(times[-1])), np.eye(3).ravel(), t_eval=times, rtol=1e-11, atol=1e-13
    )
    if not solution.success:
        raise ValueError("independent reference ODE did not converge")
    return solution.y.T.reshape(-1, 3, 3)


def physics_trial() -> dict:
    """Curved three-axis rotation, non-square smooth continuous texture, CPU float64.

    A declared software fixture, deliberately separate from natural-image quality.
    Compare 16/32/64/128 samples with independently converged 513/1025 integration.
    """
    shape = (24, 32)
    k = np.array([[90.0, 0, 15.5], [0, 95.0, 11.5], [0, 0, 1]])

    def rates(t):
        return np.array([0.6 * np.sin(11 * t), 0.4 * np.cos(7 * t), 0.2 * t])

    yy, xx = np.mgrid[: shape[0], : shape[1]]
    pixels = np.stack((xx, yy, np.ones_like(xx))).reshape(3, -1)

    def texture(u, v):
        return 0.4 + 0.003 * u + 0.002 * v + 0.03 * np.sin(0.025 * u + 0.035 * v)

    reference_pose = reference_rotations(np.array([0.1]), rates)[0]

    def project(query):
        rotations = reference_rotations(query, rates)
        poses = k @ reference_pose.T @ rotations @ np.linalg.inv(k)
        points = poses @ pixels
        return points[:, :2] / points[:, 2:]

    def continuous(count):
        points = project(np.linspace(0.02, 0.18, count))
        values = texture(points[:, 0], points[:, 1])
        return np.trapezoid(values, dx=1 / (count - 1), axis=0).reshape(shape)

    reference, coarser = continuous(1025), continuous(513)
    imu_times = np.linspace(0, 0.2, 201)
    sharp = torch.tensor(texture(xx, yy))[None]
    rows = []
    for count in (16, 32, 64, 128):
        poses, weights = exposure_homographies(
            torch.tensor(imu_times),
            torch.tensor(np.stack([rates(t) for t in imu_times])),
            torch.tensor(k),
            0.02,
            0.18,
            samples=count,
        )
        operator = MotionBlur(poses, weights, shape)
        actual = operator.forward(sharp)[0].numpy()
        support = operator.mask.numpy()
        points = poses.numpy() @ pixels
        discrepancy = np.linalg.norm(
            points[:, :2] / points[:, 2:] - project(np.linspace(0.02, 0.18, count)), axis=1
        )
        rows.append(
            {
                "samples": count,
                "relative_rms": float(
                    np.linalg.norm((actual - reference)[support])
                    / np.linalg.norm(reference[support])
                ),
                "trajectory_median_pixels": float(np.median(discrepancy)),
                "trajectory_p95_pixels": float(np.quantile(discrepancy, 0.95)),
                "retained_fraction": float(support.mean()),
            }
        )
    return {
        "fixture": "smooth continuous texture; curved three-axis rotation; 24x32",
        "reference_relative_change": float(
            np.linalg.norm(reference - coarser) / np.linalg.norm(reference)
        ),
        "quadrature": rows,
        "hardware_validation": "unavailable",
    }


def covariance_trial(*, trials: int = 4096, seed: int = 82) -> dict:
    """Known affine sharp pilot, independent analytic Y-rotation nuisance draws.

    This tests the small-error linear covariance mechanism, not deployable pilot quality.
    Coverage uncertainty uses independent trials, not correlated pixels as replicates.
    """
    if trials < 2 or seed < 0:
        raise ValueError("at least two trials and a nonnegative seed required")
    size, focal, center = 7, 30.0, 3.0
    yy, xx = np.mgrid[:size, :size].astype(float)
    sharp = torch.tensor(0.4 + 0.01 * xx + 0.02 * yy)[None]
    times = torch.linspace(0, 0.1, 21, dtype=torch.float64)
    gyro = torch.zeros(len(times), 3, dtype=times.dtype)
    gyro[:, 1] = 1.2
    k = torch.tensor([[focal, 0, center], [0, focal, center], [0, 0, 1]], dtype=times.dtype)
    mask = torch.zeros(size, size, dtype=torch.bool)
    mask[2:-2, 2:-2] = True

    def render(bias):
        nuisance = torch.cat((bias.new_zeros(2), bias, bias.new_zeros(4)))
        poses, weights = exposure_homographies(
            times, gyro, k, 0.021, 0.079, samples=64, nuisance=nuisance
        )
        return MotionBlur(poses, weights, (size, size), mask=mask).forward(sharp)

    sigma, noise_std = 0.01, 0.00001
    mode = parameter_modes(
        render, torch.zeros(1, dtype=times.dtype), torch.tensor([[sigma**2]], dtype=times.dtype)
    )[0, 0][mask].numpy()
    rng = np.random.default_rng(seed)
    bias = rng.normal(0, sigma, trials)
    x, y = xx[mask.numpy()], yy[mask.numpy()]
    px, py = (x - center) / focal, (y - center) / focal

    def independent(rates):
        value = np.zeros((len(rates), len(x)))
        query = np.linspace(-0.029, 0.029, 129)
        weights = np.ones(129) / 128
        weights[[0, -1]] *= 0.5
        for t, weight in zip(query, weights, strict=True):
            angle = rates[:, None] * t
            z = -np.sin(angle) * px + np.cos(angle)
            u = focal * (np.cos(angle) * px + np.sin(angle)) / z + center
            v = focal * py / z + center
            value += weight * (0.4 + 0.01 * u + 0.02 * v)
        return value

    residual = independent(1.2 - bias) - independent(np.array([1.2]))
    empirical = np.cov(residual, rowvar=False)
    predicted = np.outer(mode, mode)
    total = residual + rng.normal(0, noise_std, residual.shape)
    covered = (np.abs(total) <= 1.95996398454 * np.sqrt(mode**2 + noise_std**2)).mean(1)
    return {
        "trials": trials,
        "seed": seed,
        "pilot": "known sharp oracle diagnostic",
        "calibration_covariance_relative_error": float(
            np.linalg.norm(empirical - predicted) / np.linalg.norm(predicted)
        ),
        "marginal_95_coverage": float(covered.mean()),
        "coverage_trial_standard_error": float(covered.std(ddof=1) / np.sqrt(trials)),
        "scope": "small Y-axis bias; affine texture; no hardware or pilot-quality claim",
    }


def directional_mtf(kernel, frequencies, angle):
    """Magnitude of a normalized discrete PSF's directional Fourier response.

    Compare with measured target response only after accounting for stationary optics
    and sensor response; this function alone is not a slanted-edge calibration method.
    """
    kernel, frequencies = np.asarray(kernel), np.asarray(frequencies)
    if kernel.ndim != 2 or (kernel < 0).any() or not np.isclose(kernel.sum(), 1):
        raise ValueError("MTF requires a nonnegative normalized 2D kernel")
    y, x = np.mgrid[: kernel.shape[0], : kernel.shape[1]]
    projection = x * np.cos(angle) + y * np.sin(angle)
    return np.abs(
        np.sum(kernel * np.exp(-2j * np.pi * frequencies[:, None, None] * projection), axis=(1, 2))
    )
