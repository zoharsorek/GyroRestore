"""Procedural development pairs rendered independently of the discrete blur code."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise, parameter_modes


@dataclass(frozen=True)
class SyntheticExample:
    sharp: Tensor
    observed: Tensor
    times: Tensor
    gyro: Tensor
    intrinsics: Tensor
    operator: MotionBlur
    variance: Tensor
    parameter_covariance: Tensor

    def noise(self, image: Tensor, mode: str) -> LowRankNoise:
        """Use measured gyro and a fixed pilot image; never the sharp target."""
        mask = self.operator.mask[None].expand_as(image)
        if mode == "none":
            return LowRankNoise(self.variance, mask=mask)
        if mode not in {"diagonal", "structured"}:
            raise ValueError("uncertainty mode must be none, diagonal, or structured")

        def render(phi):
            poses, weights = exposure_homographies(
                self.times, self.gyro, self.intrinsics, 0.01, 0.05, samples=8, nuisance=phi
            )
            op = MotionBlur(poses, weights, self.operator.shape, mask=self.operator.mask)
            return op.forward(image.detach())

        modes = parameter_modes(render, self.times.new_zeros(7), self.parameter_covariance)
        noise = LowRankNoise(self.variance, modes, mask=mask)
        return noise.diagonal() if mode == "diagonal" else noise


def make_example(
    seed: int,
    *,
    size: int = 24,
    noise_std: float = 0.01,
    gyro_std: float = 0.05,
    render_samples: int = 129,
) -> SyntheticExample:
    """Continuous textures + analytic Y-axis rotation + independent sensor noise.

    The observation renderer uses NumPy closed-form projection and dense temporal
    integration, not MotionBlur.forward. This tests modest discretization mismatch.
    The known generating motion is deliberately absent from the inference interface.
    """
    if seed < 0 or size < 12 or noise_std <= 0 or gyro_std < 0 or render_samples < 3:
        raise ValueError("invalid synthetic seed, size, noise, or render resolution")
    if not np.isfinite([noise_std, gyro_std]).all():
        raise ValueError("noise parameters must be finite")
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(1, 7, size=(6, 2))
    phases = rng.uniform(0, 2 * np.pi, size=6)
    amplitudes = rng.uniform(0.03, 0.1, size=6)

    def texture(x, y):
        value = np.full_like(x, 0.5)
        for frequency, phase, amplitude in zip(frequencies, phases, amplitudes, strict=True):
            value += amplitude * np.sin(
                (frequency[0] * x + frequency[1] * y) * np.pi / size + phase
            )
        return np.clip(value, 0, 1)

    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    focal, center = 1.8 * size, (size - 1) / 2
    true_rate = rng.uniform(0.8, 2.2) * rng.choice([-1, 1])
    px, py = (xx - center) / focal, (yy - center) / focal
    accumulation = np.zeros_like(xx)
    weights = np.ones(render_samples)
    weights[[0, -1]] = 0.5
    weights /= weights.sum()
    for relative_time, weight in zip(
        np.linspace(-0.02, 0.02, render_samples), weights, strict=True
    ):
        angle = true_rate * relative_time
        z = -np.sin(angle) * px + np.cos(angle)
        u = focal * (np.cos(angle) * px + np.sin(angle)) / z + center
        v = focal * py / z + center
        accumulation += weight * texture(u, v)
    sharp = torch.tensor(texture(xx, yy), dtype=torch.float32)[None]
    observed = torch.tensor(accumulation + rng.normal(0, noise_std, xx.shape), dtype=torch.float32)[
        None
    ]
    times = torch.linspace(0, 0.06, 13)
    gyro = torch.zeros(len(times), 3)
    gyro[:, 1] = true_rate + rng.normal(0, gyro_std)
    k = torch.tensor([[focal, 0, center], [0, focal, center], [0, 0, 1]], dtype=torch.float32)
    poses, exposure_weights = exposure_homographies(times, gyro, k, 0.01, 0.05, samples=8)
    operator = MotionBlur(poses, exposure_weights, (size, size))
    covariance = torch.zeros(7, 7)
    covariance[2, 2] = gyro_std**2
    return SyntheticExample(
        sharp,
        observed,
        times,
        gyro,
        k,
        operator,
        torch.full_like(sharp, noise_std**2),
        covariance,
    )
