"""019 §8a bias visibility pre-check: seeded bias vectors and the frozen reading."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from bias_visibility import bias, bias_sd, reading  # noqa: E402


def test_bias_is_seeded_signed_and_only_in_b():
    sd = np.array([0.01, 0.02, 0.03])
    a, b = bias(6, 1, sd), bias(6, -2, sd)
    assert a[0] == 0 and a[4:].abs().sum() == 0
    assert np.allclose(np.abs(a[1:4].numpy()), sd) and np.allclose(
        b[1:4].numpy(), -2 * a[1:4].numpy()
    )
    assert np.allclose(bias(6, 1, sd).numpy(), a.numpy())


def test_sd_comes_from_the_20_committed_fits():
    sd = bias_sd()
    assert sd.shape == (3,) and np.all((sd > 0.005) & (sd < 0.03))


def test_reading_threshold_on_one_sd():
    rows = [{"loss": {"-1": 0.29, "1": 0.31, "-2": 1.0, "2": 1.0}}] * 3
    assert reading(rows)["visible"]  # mean 0.30
    rows = [{"loss": {"-1": 0.2, "1": 0.3, "-2": 1.0, "2": 1.0}}] * 3
    assert not reading(rows)["visible"]
