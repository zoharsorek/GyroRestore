"""Independent projection, exposure, and exact-adjoint tests for the source adapter."""

import numpy as np
import pytest
import torch

from gyrorestore import motion_field as m

K = np.array([[100.0, 0, 8], [0, 100.0, 8], [0, 0, 1]])
T = np.arange(11, dtype=np.int64) * 5_000_000


def test_zero_motion_identity_and_clock_origin():
    field = m.generate(T + 1_700_000_000_000_000_000, np.zeros((11, 3)), K, (16, 16))
    np.testing.assert_array_equal(field.vectors, np.zeros((8, 8, 16), np.float32))
    image = torch.rand(1, 16, 16)
    torch.testing.assert_close(field.operator().forward(image), image)


def test_constant_z_rotation_independent_analytic_and_adjoint():
    rates = np.tile([0.0, 0.0, 0.5], (11, 1))
    field = m.generate(T, rates, K, (16, 16))
    angles = -0.5 * np.linspace(-0.025, 0.025, 9)
    poses = []
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        poses.append(K @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.linalg.inv(K))
    np.testing.assert_allclose(field.point_homographies, poses, atol=1e-12)
    y, x = np.mgrid[0:16:2, 0:16:2]
    grid = np.stack([x, y, np.ones_like(x)], -1)
    tracks = np.einsum("tij,hwj->thwi", poses, grid)
    tracks = tracks[..., :2] / tracks[..., 2:]
    expected = np.diff(tracks, axis=0).transpose(1, 2, 0, 3).reshape(8, 8, 16)
    np.testing.assert_allclose(field.vectors, expected, atol=1e-7)
    op = field.operator()
    np.testing.assert_allclose(op.homographies.numpy(), np.linalg.inv(poses), atol=1e-7)
    a, b = torch.randn(1, 16, 16), torch.randn(1, 16, 16)
    torch.testing.assert_close(
        (op.forward(a) * b).sum(), (a * op.adjoint(b)).sum(), atol=1e-5, rtol=1e-5
    )


def test_asymmetric_motion_retained_poses_and_resampling():
    rates = np.stack([np.linspace(-1, 2, 11), np.arange(11) ** 2 / 100, np.sin(np.arange(11))], -1)
    field = m.generate(T, rates, K, (16, 16))
    y, x = np.mgrid[0:16:2, 0:16:2]
    tracks = np.einsum(
        "tij,hwj->thwi", field.point_homographies, np.stack([x, y, np.ones_like(x)], -1)
    )
    tracks = tracks[..., :2] / tracks[..., 2:]
    expected = np.diff(tracks, axis=0).transpose(1, 2, 0, 3).reshape(8, 8, 16)
    np.testing.assert_allclose(field.vectors, expected, atol=1e-6)
    resampled = m.from_exposure(T * 1e-9, rates, K, (16, 16), 0.0, 0.05)
    np.testing.assert_allclose(resampled.vectors, field.vectors, atol=1e-6)
    # Four measured intervals (2 ms at 2 kHz) are accepted, without inventing observations.
    short = m.from_exposure(np.linspace(0, 0.002, 5), np.zeros((5, 3)), K, (16, 16), 0, 0.002)
    assert short.vectors.shape == (8, 8, 16)


@pytest.mark.parametrize(
    "args",
    [
        (T[:10], np.zeros((11, 3)), K, (16, 16)),
        (T.astype(float), np.zeros((11, 3)), K, (16, 16)),
        (T, np.full((11, 3), np.nan), K, (16, 16)),
        (T, np.zeros((11, 3)), np.zeros((3, 3)), (16, 16)),
        (T, np.zeros((11, 3)), K, (15, 16)),
    ],
)
def test_generate_rejects_invalid(args):
    with pytest.raises(ValueError, match="require 11"):
        m.generate(*args)


def test_bad_exposure_and_nonfinite_projection(monkeypatch):
    with pytest.raises(ValueError, match="bracket"):
        m.from_exposure([0, 1], np.zeros((2, 3)), K, (16, 16), 0, 2)
    original = m.np.load
    monkeypatch.setattr(m.np, "load", lambda *a, **kw: original(*a, **kw) * np.nan)
    with pytest.raises(ValueError, match="camera plane"):
        m.generate(T, np.zeros((11, 3)), K, (16, 16))


def test_verbatim_generator_crop_parity(tmp_path):
    import ast
    import os

    from gyrorestore.gyrodeblur import verified_source

    source = verified_source("generate_camera_motion_field.py").replace(
        "starting_point = ...", "starting_point = 0"
    )
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    rates = np.random.default_rng(317).normal(size=(11, 3)) * 0.1
    y, x = np.mgrid[180:196:2, 320:336:2]
    namespace = {
        "np": np,
        "os": os,
        "einsum": np.einsum,
        "timestamp": T,
        "ang_vel_x": rates[:, 0],
        "ang_vel_y": rates[:, 1],
        "ang_vel_z": rates[:, 2],
        "center_vectors": np.stack([x, y, np.ones_like(x)], -1).astype(float),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<reference>", "exec"), namespace)
    folder = tmp_path / "test/camera_motion_field"
    folder.mkdir(parents=True)
    namespace["generate_camera_motion_field"]("reference", "test", str(tmp_path))
    k = np.array([[2139.03493, 0, 960 - 320], [0, 2133.82853, 540 - 180], [0, 0, 1]])
    field = m.generate(T, rates, k, (16, 16))
    np.testing.assert_allclose(field.vectors, np.load(folder / "reference.npy"), atol=1e-5, rtol=0)


def test_inverse_warp_matches_independent_scalar_renderer():
    rates = np.stack([np.linspace(-0.3, 1, 11), np.full(11, 0.13), np.linspace(0.1, -0.2, 11)], -1)
    field = m.generate(T, rates, K, (16, 16))
    op = field.operator()
    image = np.random.default_rng(818).random((16, 16)).astype(np.float32)
    expected = np.zeros((16, 16))
    valid = np.ones((16, 16), dtype=bool)
    weights = np.array([0.5] + [1.0] * 7 + [0.5]) / 8
    for pose, weight in zip(field.point_homographies, weights, strict=True):
        for y in range(16):
            for x in range(16):
                point = np.linalg.solve(pose, [x, y, 1.0])
                u, v = point[:2] / point[2]
                valid[y, x] &= point[2] > 1e-8 and 0 <= u <= 15 and 0 <= v <= 15
                ix, iy = int(np.floor(u)), int(np.floor(v))
                for dy in (0, 1):
                    for dx in (0, 1):
                        if 0 <= ix + dx < 16 and 0 <= iy + dy < 16:
                            expected[y, x] += (
                                weight
                                * image[iy + dy, ix + dx]
                                * (1 - abs(u - ix - dx))
                                * (1 - abs(v - iy - dy))
                            )
    actual = op.forward(torch.from_numpy(image)[None])[0].numpy()
    np.testing.assert_array_equal(op.mask.numpy(), valid)
    np.testing.assert_allclose(actual, expected * valid, atol=2e-6, rtol=0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_axis_signs_against_independent_rodrigues(axis):
    rates = np.zeros((11, 3))
    rates[:, axis] = 0.5
    field = m.generate(T, rates, K, (16, 16))
    unit = np.eye(3)[axis]
    x, y, z = unit
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    poses = []
    for elapsed in np.linspace(-0.025, 0.025, 9):
        angle = -0.5 * elapsed
        rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
        poses.append(K @ rotation @ np.linalg.inv(K))
    np.testing.assert_allclose(field.point_homographies, poses, atol=1e-12)


def test_path_length_sums_increments_not_spread():
    """Arc length is the sum of increment magnitudes, against an analytic construction.

    This is deliberately not the spread about the mean: sampling adequacy is set by how
    far a point travels, and a long straight sweep needs more samples than a short one
    regardless of how far either strays from its own average position.
    """
    vectors = np.zeros((4, 6, 16), np.float32)
    vectors[..., 0::2], vectors[..., 1::2] = 0.75, 1.0
    field = m.MotionField(vectors, np.broadcast_to(np.eye(3), (9, 3, 3)).copy(), (8, 12))
    step = float(np.hypot(0.75, 1.0))
    assert field.path_length() == pytest.approx(8 * step)


@pytest.mark.parametrize(
    ("spacing", "expected"),
    [(1.0, 9), (0.25, 33), (0.1, 81), (1000.0, 9)],
)
def test_pose_count_is_odd_scales_with_density_and_never_coarsens(spacing, expected):
    """Counts place samples `spacing` apart, stay odd, and floor at the released nine."""
    vectors = np.zeros((2, 2, 16), np.float32)
    vectors[..., 0::2] = 1.0  # unit increments: path length is exactly 8 px
    field = m.MotionField(vectors, np.broadcast_to(np.eye(3), (9, 3, 3)).copy(), (8, 8))
    assert field.path_length() == pytest.approx(8.0)
    assert field.pose_count(spacing) == expected


@pytest.mark.parametrize("spacing", [0.0, -1.0, float("nan")])
def test_pose_count_rejects_invalid_spacing(spacing):
    field = m.generate(T, np.zeros((11, 3)), K, (16, 16))
    with pytest.raises(ValueError):
        field.pose_count(spacing)


def test_operator_default_unchanged_and_spacing_preserves_endpoints():
    """Default stays at nine poses; a denser operator keeps endpoints AND the midpoint.

    Every frozen report was produced at nine, so the default must not move. Slerp
    evaluated at its knots returns the original rotations, so the first and last poses
    of a resampled operator must equal the released ones exactly - a denser sampling
    of the same path, not a different path.
    """
    rates = np.zeros((11, 3))
    rates[:, 1] = np.linspace(0.4, 1.6, 11)
    field = m.generate(T, rates, K, (16, 16))

    assert field.operator().homographies.shape[0] == 9
    count = field.pose_count(0.5)
    dense = field.operator(spacing=0.5, intrinsics=K)
    assert dense.homographies.shape[0] == count > 9

    base = np.linalg.inv(field.point_homographies)
    got = dense.homographies.numpy()
    for index, reference in ((0, base[0]), (-1, base[-1])):
        np.testing.assert_allclose(
            got[index] / got[index][2, 2], reference / reference[2, 2], atol=1e-4
        )
    # Protocol 013 requires the midpoint identity as well as the endpoints. Slerp lands
    # on knot 4 at t=0.5 only when the count is odd, so this pins why odd is required:
    # an even count would pass the endpoint assertions and silently move the reference.
    middle = got[len(got) // 2]
    np.testing.assert_allclose(middle / middle[2, 2], np.eye(3), atol=1e-9)

    assert dense.weights.sum().item() == pytest.approx(1.0)
    assert dense.weights[0].item() == pytest.approx(dense.weights[-1].item())
    assert dense.weights[1].item() == pytest.approx(2 * dense.weights[0].item())


def test_operator_spacing_requires_intrinsics():
    """The poses are K R K^-1, so rotations cannot be recovered without K."""
    field = m.generate(T, np.zeros((11, 3)), K, (16, 16))
    with pytest.raises(ValueError, match="intrinsics"):
        field.operator(spacing=2.0)


def test_slerp_preserves_analytic_path_endpoints_and_midpoint():
    """Exact analytic reference for resample, and the guard the midpoint rests on.

    This lived in test_degradation_feasibility while that module defined `resample`.
    The function now belongs to motion_field, and so does its contract - in
    particular the even-count rejection, which is what makes the midpoint invariant
    asserted above hold. Keeping the two halves of that argument in one file also
    makes this test file self-sufficient for its own module: without it,
    motion_field reaches 100% only through another module's tests.
    """
    k = np.array([[100.0, 0, 32], [0, 100.0, 8], [0, 0, 1]])

    def rotation(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    points = np.stack([k @ rotation(a) @ np.linalg.inv(k) for a in np.linspace(-0.02, 0.02, 9)])
    actual = m.resample(points, 33, k)
    expected = np.stack([k @ rotation(a) @ np.linalg.inv(k) for a in np.linspace(-0.02, 0.02, 33)])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(actual[16], np.eye(3), atol=1e-12)
    with pytest.raises(ValueError, match="odd"):
        m.resample(points, 4, k)
