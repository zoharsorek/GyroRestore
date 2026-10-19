"""019 §12 S oracle recipe: the zero recipe is the identity, and a known recipe is recovered."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from s_oracle_recipe import KM, apply, fit  # noqa: E402

from gyrorestore.motion_field import generate  # noqa: E402

T = np.arange(11, dtype=np.int64) * 2_000_000
W = np.stack([np.linspace(0.1, 0.3, 11), np.linspace(-0.2, 0.1, 11), np.full(11, 0.05)], 1)


def test_zero_recipe_is_identity_and_a_known_recipe_is_recovered():
    poses = generate(T, W, KM, (720, 1280)).point_homographies
    assert np.allclose(apply(poses, np.zeros(7)), poses, atol=1e-9)
    p = np.array([0.0, 0.002, -0.001, 0.0005, 0.0, 0.0, 0.0])
    got = fit(poses, apply(poses, p))
    assert np.abs(got[1:4] - p[1:4]).max() < 1e-4


def test_bounded_fit_stays_inside_the_bounds():
    from s_oracle_recipe import limits

    poses = generate(T, W, KM, (720, 1280)).point_homographies
    bound = limits(0.0476)
    p = np.array([0.0, 0.01, -0.01, 0.0, 0.0, 0.0, 0.0])  # b far beyond 0.05 rad/s x 47.6 ms
    got = fit(poses, apply(poses, p), bound)
    assert (np.abs(got) <= bound + 1e-12).all() and np.isclose(abs(got[1]), bound[1])
