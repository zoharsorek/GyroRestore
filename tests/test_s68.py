"""Independent observation/scoring checks for fixed-H stage-count experiment."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s68_controls import ARMS, NOISE_SIGMA, masks, measures, observation

from gyrorestore.pnp import restore_pnp, schedule


def test_primary_schedules_share_terminal_strength():
    for name in ["one_terminal", "four_continuation", "eight_continuation"]:
        rho, sigma = schedule(NOISE_SIGMA, **ARMS[name])
        assert sigma[-1] == pytest.approx(0.005)
        assert rho[-1] == pytest.approx(0.23)
    assert schedule(NOISE_SIGMA, **ARMS["one_original_start"])[1][0] == pytest.approx(49 / 255)


def test_mask_noise_and_known_error():
    sharp = torch.full((3, 384, 384), 0.4)
    support = torch.ones(384, 384, dtype=torch.bool)
    support[100, 100] = False
    scopes = masks(sharp, support)
    assert not scopes["score"][99:102, 99:102].any()
    assert torch.equal(scopes["score"], scopes["flat"])
    y = observation(sharp, support, 17)
    assert torch.equal(y, observation(sharp, support, 17))
    assert torch.equal(y[:, ~support], sharp[:, ~support])
    assert float((y - sharp)[:, support].std()) == pytest.approx(NOISE_SIGMA, rel=0.01)
    stats = measures(sharp + 0.1, sharp, scopes)
    assert stats["score"]["psnr_unclipped"] == pytest.approx(20, abs=1e-5)
    assert stats["flat"]["laplacian_error_rms"] == pytest.approx(0, abs=1e-10)
    assert stats["score"]["outside01_fraction"] == 0
    empty = measures(sharp, sharp, dict(empty=torch.zeros_like(support), all=support))
    assert empty["empty"]["rmse"] is None
    assert empty["all"]["psnr_unclipped"] == 300
    edge = sharp.clone()
    edge[:, :, 192:] += 0.4
    assert not masks(edge, support)["flat"][150:200, 191:193].any()


@pytest.mark.parametrize("arm", ["one_terminal", "four_continuation", "eight_continuation"])
def test_declared_paths_match_independent_fourier_updates(arm):
    y = torch.arange(72, dtype=torch.float64).reshape(1, 8, 9) / 72
    kernel = np.zeros((8, 9))
    kernel[0, :3] = [0.2, 0.5, 0.3]
    frequency = np.fft.fft2(kernel)
    settings = ARMS[arm]
    levels = np.geomspace(settings["start_sigma"], NOISE_SIGMA, settings["stages"])
    expected = y.numpy().copy()
    for sigma in levels:
        rho = 0.23 * NOISE_SIGMA**2 / sigma**2
        expected = (
            np.fft.ifft2(
                (frequency.conj() * np.fft.fft2(y.numpy()) + rho * np.fft.fft2(expected))
                / (abs(frequency) ** 2 + rho)
            ).real
            * 0.9
        )
    result = restore_pnp(
        y,
        lambda x: 0.2 * x + 0.5 * x.roll(1, -1) + 0.3 * x.roll(2, -1),
        lambda x: 0.2 * x + 0.5 * x.roll(-1, -1) + 0.3 * x.roll(-2, -1),
        lambda x, _: x * 0.9,
        noise_sigma=NOISE_SIGMA,
        cg_steps=200,
        rtol=1e-12,
        **settings,
    )
    assert all(s.converged for s in result.solves)
    np.testing.assert_allclose(result.image.numpy(), expected, atol=2e-8, rtol=2e-8)
    assert math.isfinite(float(result.image.mean()))
