import csv

import numpy as np
import pytest

from gyrorestore.data import ClockMap, Exposure, read_camera, read_yost


def write_csv(tmp_path, rows):
    path = tmp_path / "capture.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    return path


def test_large_integer_clock_and_scale():
    origin = 1_765_828_874_440_996_900
    clock = ClockMap(origin, 2, 1e-9)
    np.testing.assert_allclose(
        clock(np.array([origin, origin + 1, origin + 7], dtype=np.int64)),
        [2, 2 + 1e-9, 2 + 7e-9],
        rtol=0,
        atol=1e-15,
    )
    # Difference exceeds int64 but Python subtraction remains well defined.
    assert ClockMap(-(2**63), 0, 1)(np.array([2**63 - 1], dtype=np.int64))[0] > 0


@pytest.mark.parametrize("args", [(0, float("nan"), 1), (0, 0, 0), (0, 0, float("inf"))])
def test_invalid_clock(args):
    with pytest.raises(ValueError):
        ClockMap(*args)


def test_clock_rejects_float_ticks():
    with pytest.raises(ValueError, match="int64"):
        ClockMap(0, 0, 1)(np.array([1.0]))


def test_yost_keeps_device_clock_despite_batched_host(tmp_path):
    path = write_csv(
        tmp_path,
        [
            ["system_time_ns", "misleading", "eight", "column", "header"],
            [100, "(10, 84)", "[500, [1, 2, 3], [4, 5, 6]]"],
            [100, "(20, 84)", "[1000, [2, 3, 4], [5, 6, 7]]"],
        ],
    )
    recording = read_yost(path)
    assert recording.ticks.tolist() == [500, 1000]
    assert recording.host_ns.tolist() == [100, 100]
    np.testing.assert_equal(recording.gyro[0], [1, 2, 3])
    np.testing.assert_equal(recording.accel[1], [5, 6, 7])


@pytest.mark.parametrize(
    "payload",
    [
        "[1.2,[1,2,3],[4,5,6]]",
        "[1,[1,2],[4,5,6]]",
        "[1,[1e999,2,3],[4,5,6]]",
        "not python",
        "__import__('os').system('false')",
        "None",
    ],
)
def test_invalid_yost_payload(tmp_path, payload):
    path = write_csv(tmp_path, [["system_time_ns"], [100, "packet", payload]])
    with pytest.raises(ValueError, match="line 2"):
        read_yost(path)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [["wrong"]],
        [["system_time_ns"]],
        [["system_time_ns"], [1, 2]],
        [["system_time_ns"], [1, "p", "[2,[1,2,3],[1,2,3]]"], [2, "p", "[1,[1,2,3],[1,2,3]]"]],
    ],
)
def test_invalid_yost_recording(tmp_path, rows):
    with pytest.raises(ValueError):
        read_yost(write_csv(tmp_path, rows))


CAMERA_HEADER = ["frame_number", "hardware_timestamp_ns", "exposure_duration_ns"]


def test_camera_uses_hardware_and_explicit_event(tmp_path):
    rows = [
        CAMERA_HEADER + ["normalized_exposure_start_ns"],
        [0, 1000, 190, -100],
        [1, 1200, 190, -1],
    ]
    frames = read_camera(write_csv(tmp_path, rows))
    assert frames[0] == Exposure(0, 1000, 190)
    assert frames[0].interval(ClockMap(1000, 0, 0.001), timestamp_event="start") == (0, 0.19)
    assert frames[0].interval(ClockMap(1000, 0, 0.001), timestamp_event="end") == (-0.19, 0)
    with pytest.raises(ValueError, match="explicitly"):
        frames[0].interval(ClockMap(0, 0, 1), timestamp_event="unknown")


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [CAMERA_HEADER],
        [CAMERA_HEADER, [0, 100, 0]],
        [CAMERA_HEADER, [0, 100, 10], [0, 200, 10]],
        [CAMERA_HEADER, [0, 100, 10], [1, 90, 10]],
        [CAMERA_HEADER, ["bad", 100, 10]],
        [CAMERA_HEADER, [-1, 100, 10]],
    ],
)
def test_invalid_camera(tmp_path, rows):
    with pytest.raises(ValueError):
        read_camera(write_csv(tmp_path, rows))
