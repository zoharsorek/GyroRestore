"""Independent geometric recovery, spatial variation, and rejection of corrupt CMFs."""

import numpy as np
import pytest

from gyrorestore.cmf_operator import decode, uniform
from gyrorestore.motion_field import generate


def test_original_generator_full_geometry_and_uniform_control():
    times = np.arange(11, dtype=np.int64) * 5_000_000
    k = np.array([[90, 0, 40], [0, 85, 24], [0, 0, 1]])
    rates = np.column_stack((np.arange(11) / 10, np.cos(np.arange(11)), np.ones(11)))
    original = generate(times, rates, k, (48, 80))
    recovered, errors = decode(original.vectors)
    expected = original.point_homographies / original.point_homographies[:, 2:3, 2:3]
    np.testing.assert_allclose(recovered.point_homographies, expected, atol=1e-7)
    assert max(errors) < 1e-5
    control = uniform(recovered.point_homographies, recovered.shape)
    center = np.array([39.5, 23.5, 1])
    a, b = control @ center, recovered.point_homographies @ center
    np.testing.assert_allclose(a[:, :2] / a[:, 2:], b[:, :2] / b[:, 2:])
    assert not np.allclose(control, recovered.point_homographies)
    np.testing.assert_allclose(control[:, :2, :2], np.broadcast_to(np.eye(2), (9, 2, 2)))


@pytest.mark.parametrize(
    "field", [np.zeros((3, 3, 16)), np.zeros((8, 8, 15)), np.full((8, 8, 16), np.nan)]
)
def test_invalid_inputs(field):
    with pytest.raises(ValueError, match="finite"):
        decode(field)


def test_zero_motion_and_nonprojective_corruption():
    field = np.zeros((8, 8, 16), np.float32)
    recovered, _ = decode(field)
    np.testing.assert_allclose(
        recovered.point_homographies, np.broadcast_to(np.eye(3), (9, 3, 3)), atol=1e-12
    )
    with pytest.raises(ValueError, match="positive"):
        decode(field, tolerance=0)
    field[3, 3, 0] = 5
    with pytest.raises(ValueError, match="reprojection"):
        decode(field)
