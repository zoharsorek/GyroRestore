"""Numerical filter contracts, constant preservation and exact image-space interface."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s57_output_filters as sweep  # noqa: E402


@pytest.mark.parametrize(
    "spec",
    [s for s in sweep.specifications() if s["family"] != "DRUNet post-filter"],
    ids=lambda s: s["id"],
)
def test_filters_preserve_constant_rgb_without_channel_mixing(spec):
    x = np.broadcast_to(np.array([0.2, 0.4, 0.7], np.float32), (48, 52, 3)).copy()
    out = sweep.apply_filter(x, x, spec)
    assert out.shape == x.shape and np.isfinite(out).all()
    np.testing.assert_allclose(out, x, atol=2e-5, rtol=0)


def test_guided_filter_constant_guide_is_two_box_averages():
    from scipy.ndimage import uniform_filter

    rng = np.random.default_rng(57)
    x = rng.random((40, 42, 3), dtype=np.float32)
    guide = np.full_like(x, 0.5)
    expected = uniform_filter(
        uniform_filter(x, size=(7, 7, 1), mode="reflect"), size=(7, 7, 1), mode="reflect"
    )
    np.testing.assert_allclose(sweep.guided(x, guide, 3, 0.001), expected, atol=1e-6)


def test_spectral_identity_and_no_wraparound_for_edge_impulse():
    x = np.zeros((80, 88, 3), np.float32)
    x[40, 0, 0] = 1
    np.testing.assert_allclose(sweep.spectral(x, "Laplacian smoothing", 0), x, atol=1e-7)
    smooth = sweep.spectral(x, "Laplacian smoothing", 2)
    assert np.abs(smooth[:, -5:, 0]).max() < 1e-5
    assert np.abs(smooth[..., 1:]).max() == 0


def test_drunet_receives_encoded_rgb_and_normalized_sigma():
    x = np.full((48, 48, 3), 0.5, np.float32)

    def fake(image, sigma):
        np.testing.assert_array_equal(image, x)
        assert sigma == 15 / 255
        return image

    spec = next(
        s
        for s in sweep.specifications()
        if s["family"] == "DRUNet post-filter" and s["parameters"]["sigma"] == 15
    )
    np.testing.assert_array_equal(sweep.apply_filter(x, x, spec, fake), x)
    with pytest.raises(ValueError, match="pinned"):
        sweep.apply_filter(x, x, spec)
    with pytest.raises(ValueError, match="Unknown"):
        sweep.apply_filter(x, x, dict(family="bad", parameters={}))
    with pytest.raises(ValueError, match="invalid"):
        sweep.apply_filter(x, x, spec, lambda *_: x * np.nan)
