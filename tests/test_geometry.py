import math

import pytest
import torch

from gyrorestore.geometry import exposure_homographies, pose_count, rotation_vector
from gyrorestore.real import _gdn_angles


def test_real_gdn_preserves_time_precision_during_rate_integration():
    # The official model uses float32 rates and float64 time before computing sin/cos.
    times = [952632402381621 + i * 4757501 for i in range(11)]
    rate = [0.22136213, -0.37117672, -0.08704823]
    angles = _gdn_angles({"times_ns": times, "raw_rates": [rate] * len(times)})
    camera_rate = torch.tensor([-rate[0], rate[1], -rate[2]], dtype=torch.float32).double()
    expected = camera_rate * (4757501 * 1.25 * 1e-9)
    torch.testing.assert_close(
        torch.stack(angles), expected[:, None].expand(-1, 10), rtol=1e-14, atol=0
    )


def inputs():
    times = torch.tensor([0, 0.013, 0.037, 0.061, 0.1], dtype=torch.float64)
    gyro = torch.tensor([0, 0, 2.0], dtype=torch.float64).repeat(len(times), 1)
    return times, gyro, torch.eye(3, dtype=torch.float64)


def test_axis_rotation_against_analytic():
    actual = rotation_vector(torch.tensor([0.0, 0.0, math.pi / 2], dtype=torch.float64))
    expected = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=0)
    assert torch.autograd.gradcheck(
        rotation_vector, (torch.zeros(3, dtype=torch.float64, requires_grad=True),)
    )


@pytest.mark.parametrize(
    "v", [torch.zeros(2), torch.tensor([1, 2, 3]), torch.tensor([0.0, 0.0, float("nan")])]
)
def test_invalid_rotation(v):
    with pytest.raises(ValueError):
        rotation_vector(v)


def test_irregular_rate_integration_and_midpoint_reference():
    times, gyro, k = inputs()
    poses, weights = exposure_homographies(times, gyro, k, 0.015, 0.085, samples=3)
    for pose, dt in zip(poses, [-0.035, 0, 0.035], strict=True):
        theta = 2 * dt
        expected = torch.tensor(
            [
                [math.cos(theta), -math.sin(theta), 0],
                [math.sin(theta), math.cos(theta), 0],
                [0, 0, 1],
            ],
            dtype=torch.float64,
        )
        torch.testing.assert_close(pose, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(weights, torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64))


def test_sensor_bias_and_alignment_are_physical():
    times, gyro, k = inputs()
    phi = torch.tensor([0, 0, 0, 2, 0, 0, 0], dtype=torch.float64)
    poses, _ = exposure_homographies(times, gyro, k, 0, 0.1, nuisance=phi)
    torch.testing.assert_close(poses, k.repeat(len(poses), 1, 1), atol=1e-12, rtol=0)
    alignment = rotation_vector(torch.tensor([math.pi / 2, 0, 0], dtype=torch.float64))
    rotated, _ = exposure_homographies(times, gyro, k, 0, 0.1, samples=3, camera_from_imu=alignment)
    expected = (
        alignment
        @ rotation_vector(torch.tensor([0.0, 0.0, 0.1], dtype=torch.float64))
        @ alignment.T
    )
    torch.testing.assert_close(rotated[-1], expected, atol=1e-12, rtol=0)


def test_nuisance_and_gyro_derivatives():
    times, gyro, k = inputs()
    gyro = gyro + torch.stack((times, times.square(), times), dim=1)
    phi = torch.tensor(
        [0.001, 0.001, -0.002, 0.003, 0.002, 0.001, -0.001], dtype=torch.float64, requires_grad=True
    )

    def render(p):
        return exposure_homographies(times, gyro, k, 0.017, 0.079, samples=3, nuisance=p)[0]

    assert torch.autograd.gradcheck(render, (phi,), atol=1e-5, rtol=1e-3)
    g = gyro.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda rates: exposure_homographies(times, rates, k, 0.02, 0.08, samples=3)[0], (g,)
    )


@pytest.mark.parametrize(
    "case",
    [
        "shape",
        "dtype",
        "nonfinite",
        "order",
        "interval",
        "samples",
        "kshape",
        "kfinite",
        "singular",
        "alignmentshape",
        "reflection",
        "phishape",
        "phifinite",
        "coverage",
    ],
)
def test_invalid_geometry(case):
    t, g, k = inputs()
    kwargs = {}
    start, end = 0.02, 0.08
    if case == "shape":
        g = g[:2]
    if case == "dtype":
        g = g.float()
    if case == "nonfinite":
        g[0, 0] = float("nan")
    if case == "order":
        t[1] = t[0]
    if case == "interval":
        end = start
    if case == "samples":
        kwargs["samples"] = 1
    if case == "kshape":
        k = k[:2]
    if case == "kfinite":
        k[0, 0] = float("inf")
    if case == "singular":
        k[0, 0] = 0
    if case == "alignmentshape":
        kwargs["camera_from_imu"] = k[:2]
    if case == "reflection":
        k2 = k.clone()
        k2[0, 0] = -1
        kwargs["camera_from_imu"] = k2
    if case == "phishape":
        kwargs["nuisance"] = t.new_zeros(6)
    if case == "phifinite":
        kwargs["nuisance"] = t.new_full((7,), float("nan"))
    if case == "coverage":
        start = -0.01
    with pytest.raises(ValueError):
        exposure_homographies(t, g, k, start, end, **kwargs)


def test_zero_motion_with_realistic_intrinsics_preserves_full_image():
    from gyrorestore.exposure import render

    times = torch.linspace(0, 1, 3)
    k = torch.tensor([[2318.84, 0, 960.4], [0, 2317.19, 600.2], [0, 0, 1]])
    poses, weights = exposure_homographies(times, torch.zeros(3, 3), k, 0.1, 0.9)
    torch.testing.assert_close(poses, torch.eye(3).expand_as(poses))
    torch.testing.assert_close(weights.sum(), weights.new_tensor(1.0))
    if torch.backends.mps.is_available():
        image = torch.randn(3, 5, 6, device="mps")
        result, valid, _ = render(image, poses.numpy())
        assert valid.all()
        torch.testing.assert_close(result, image, rtol=1e-6, atol=1e-6)


def test_constant_rate_timing_offset_is_unobservable():
    t, gyro, k = inputs()
    phi = torch.zeros(7, dtype=torch.float64)
    base = exposure_homographies(t, gyro, k, 0.02, 0.07, samples=4, nuisance=phi)[0]
    phi[0] = 0.004
    shifted = exposure_homographies(t, gyro, k, 0.02, 0.07, samples=4, nuisance=phi)[0]
    torch.testing.assert_close(base, shifted, atol=1e-12, rtol=0)


def test_pose_count_from_gyro_matches_analytic_roll_arc():
    # Pure roll about the optical axis: a point at radius r sweeps the arc r * omega * T.
    times = torch.linspace(0, 0.1, 21, dtype=torch.float64)
    gyro = torch.tensor([0, 0, 2.0], dtype=torch.float64).repeat(len(times), 1)
    k = torch.tensor([[50.0, 0, 31.5], [0, 50.0, 23.5], [0, 0, 1]], dtype=torch.float64)
    corner = math.hypot(31.5, 23.5) * 2.0 * 0.07  # radius x angle over [0.015, 0.085]
    n = pose_count(times, gyro, k, 0.015, 0.085, (48, 64), spacing=1.0, quantile=1.0, minimum=1)
    expected = round(corner) + 1
    assert n == (expected if expected % 2 else expected + 1)
    assert n % 2 == 1
    mean_n = pose_count(
        times, gyro, k, 0.015, 0.085, (48, 64), spacing=1.0, quantile=0.5, minimum=1
    )
    assert mean_n < n  # edge pixels travel further than the median pixel under roll
    still = torch.zeros_like(gyro)
    assert pose_count(times, still, k, 0.015, 0.085, (48, 64)) == 9  # floor, odd


@pytest.mark.parametrize(
    "kwargs", [{"spacing": 0}, {"spacing": float("nan")}, {"quantile": 0}, {"quantile": 1.5},
               {"minimum": 0}, {"probe": 1}, {"grid": 1}]
)  # fmt: skip
def test_pose_count_rejects_invalid_settings(kwargs):
    times, gyro, k = inputs()
    with pytest.raises(ValueError):
        pose_count(times, gyro, k, 0.015, 0.085, (8, 8), **kwargs)


@pytest.mark.parametrize("rate", [(0.0, 0.0, 0.0), (0.8, -1.1, 0.6)])
def test_translation_matches_an_exact_two_view_plane(rate):
    """Protocol 015 section 2 self-check: sign and mapping direction fixed by a test.

    Points on the plane z = d (reference frame) are imaged by the camera at time t, which
    is rotated by R_rel and sits at c = (t - t_mid) v. The returned homography must map
    each observed pixel back to the point's reference pixel (zero rate: check (a);
    nonzero rate: check (b), exact here because the map is the exact plane homography).
    """
    k = torch.tensor([[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]], dtype=torch.float64)
    times = torch.linspace(0, 0.04, 9, dtype=torch.float64)
    gyro = torch.tensor([rate], dtype=torch.float64).repeat(9, 1)
    depth, velocity = 4.0, torch.tensor([0.3, -0.2, 0.15], dtype=torch.float64)
    homographies, _ = exposure_homographies(
        times, gyro, k, 0.0, 0.04, samples=5, translation=velocity / depth
    )
    zero, _ = exposure_homographies(times, gyro, k, 0.0, 0.04, samples=5)
    query = torch.linspace(0, 0.04, 5, dtype=torch.float64)
    xy = torch.tensor([[-1.0, -0.6], [0.4, 0.2], [1.2, 0.7]], dtype=torch.float64)
    points = torch.cat([xy * depth, torch.full((3, 1), depth, dtype=torch.float64)], 1)
    reference_pixels = (k @ points.T).T
    reference_pixels = reference_pixels[:, :2] / reference_pixels[:, 2:]
    for j in range(5):
        # Rotation part alone maps camera-t rays to reference rays: R_rel = K^-1 H0 K.
        r_rel = torch.linalg.inv(k) @ zero[j] @ k
        camera = (r_rel.T @ (points - (query[j] - 0.02) * velocity).T).T
        observed = (k @ camera.T).T
        observed = observed / observed[:, 2:]
        mapped = (homographies[j] @ observed.T).T
        torch.testing.assert_close(mapped[:, :2] / mapped[:, 2:], reference_pixels,
                                   atol=1e-6, rtol=0)  # fmt: skip


def test_translation_is_validated():
    times = torch.linspace(0, 0.01, 3, dtype=torch.float64)
    gyro = torch.zeros(3, 3, dtype=torch.float64)
    k = torch.eye(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        exposure_homographies(times, gyro, k, 0.0, 0.01, translation=torch.zeros(2))
    with pytest.raises(ValueError):
        exposure_homographies(
            times,
            gyro,
            k,
            0.0,
            0.01,
            translation=torch.tensor([float("nan"), 0, 0], dtype=torch.float64),
        )
