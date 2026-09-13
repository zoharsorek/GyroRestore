"""G0: lossless files, six exposure regimes and explicit calibration eligibility."""

import csv
from dataclasses import asdict, replace

import numpy as np
import pytest
import tifffile

from gyrorestore.data import ClockMap
from gyrorestore.intake import Calibration, inventory, load_calibration, read_raw, sha256


def calibration(**kwargs):
    fields = dict(
        version="fixture-v1",
        evidence="independent fixture, not hardware calibration",
        shape=(4, 6),
        intrinsics=((30, 0, 2.5), (0, 30, 1.5), (0, 0, 1)),
        camera_from_imu=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        bias_rad_s=(0, 0, 0),
        camera_clock=ClockMap(10**18, 0, 1e-9),
        imu_clock=ClockMap(0, 0, 0.001),
        timestamp_event="start",
        black_level=100,
        white_level=1100,
        read_variance=0.0001,
        max_imu_gap_s=0.002,
        image_domain="linear_undistorted",
        shutter="global",
    )
    fields.update(kwargs)
    return Calibration(**fields)


def capture(root, exposure_ms=190):
    root.mkdir(exist_ok=True)
    image = np.arange(24, dtype=np.uint16).reshape(4, 6) * 100
    tifffile.imwrite(root / "frame_000007.tiff", image)
    (root / "camera_timestamps.csv").write_text(
        "frame_number,hardware_timestamp_ns,exposure_duration_ns\n"
        f"7,{10**18 + 1000000},{exposure_ms * 1000000}\n"
    )
    with (root / "imu_yost.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system_time_ns"])
        for i in range(201):
            writer.writerow([1000, "packet", str([i, [0, 0, 0], [0, 0, 1]])])
    return image


@pytest.mark.parametrize("exposure", [190, 90, 30, 16, 8, 2])
def test_six_regimes_and_lossless_normalization(tmp_path, exposure):
    raw = capture(tmp_path, exposure)
    np.testing.assert_array_equal(read_raw(tmp_path / "frame_000007.tiff"), raw)
    c = calibration()
    normalized, mask = c.normalize(raw)
    np.testing.assert_allclose(normalized[0], (raw.astype(float) - 100) / 1000, atol=1e-7)
    np.testing.assert_array_equal(mask[0], (raw > 100) & (raw < 1100))
    result = inventory(tmp_path, identity={"split": "development"}, calibration=c)
    row = result["frames"][0]
    assert row["eligible"] and row["frame_id"] == 7
    assert row["duration_ns"] == exposure * 1000000
    lo, hi = row["imu_slice"]
    # Different calibrated clock scales may straddle an endpoint by one floating ULP.
    assert lo == 1 and hi in (exposure + 2, exposure + 3)
    assert lo * 0.001 <= row["interval_s"][0]
    assert (hi - 1) * 0.001 >= row["interval_s"][1]
    assert len(row["image"]["sha256"]) == 64
    assert result["imu"]["host_nonpositive_intervals"] == 200
    assert result["identity"] == {"split": "development"}


def test_unknown_missing_orphan_and_shape(tmp_path):
    capture(tmp_path)
    (tmp_path / "._frame_000007.tiff").write_bytes(b"apple metadata")
    result = inventory(tmp_path, identity={})
    assert result["calibration"] is None
    assert result["frames"][0]["exclusions"] == ["calibration_unknown"]
    (tmp_path / "frame_000007.tiff").rename(tmp_path / "frame_000008.tiff")
    result = inventory(tmp_path, identity={}, calibration=calibration())
    assert result["frames"][0]["exclusions"] == ["missing_image"]
    assert result["orphan_images"] == ["frame_000008.tiff"]
    tifffile.imwrite(tmp_path / "frame_000007.tiff", np.zeros((3, 3), dtype=np.uint16))
    assert (
        "shape_mismatch"
        in inventory(tmp_path, identity={}, calibration=calibration())["frames"][0]["exclusions"]
    )


def test_corrupt_duplicate_and_clock_eligibility(tmp_path):
    capture(tmp_path)
    c = calibration(camera_clock=ClockMap(10**18, -1, 1e-9))
    assert inventory(tmp_path, identity={}, calibration=c)["frames"][0]["exclusions"] == [
        "imu_not_bracketed"
    ]
    c = calibration(max_imu_gap_s=0.0009)
    assert inventory(tmp_path, identity={}, calibration=c)["frames"][0]["exclusions"] == ["imu_gap"]
    (tmp_path / "frame_000007.tiff").write_bytes(b"invalid")
    assert inventory(tmp_path, identity={})["frames"][0]["exclusions"][0].startswith(
        "unreadable_image:"
    )
    (tmp_path / "frame_7.tif").write_bytes(b"duplicate")
    with pytest.raises(ValueError, match="duplicate"):
        inventory(tmp_path, identity={})


def test_calibration_roundtrip_and_raw_contract(tmp_path):
    import json

    c = calibration()
    file = tmp_path / "calibration.json"
    file.write_text(json.dumps(asdict(c)))
    assert asdict(load_calibration(file)) == asdict(c)
    assert len(sha256(file)) == 64
    for raw in [np.zeros((4, 6, 3), dtype=np.uint8), np.zeros((4, 6), dtype=np.uint16)]:
        tifffile.imwrite(tmp_path / "image.tif", raw)
        np.testing.assert_array_equal(read_raw(tmp_path / "image.tif"), raw)
        assert c.normalize(raw)[0].shape == ((3, 4, 6) if raw.ndim == 3 else (1, 4, 6))
    for raw in [np.zeros((4, 6), dtype=np.float32), np.zeros((2, 4, 6), dtype=np.uint16)]:
        tifffile.imwrite(tmp_path / "image.tif", raw)
        with pytest.raises(ValueError, match="raw"):
            read_raw(tmp_path / "image.tif")
    with pytest.raises(ValueError, match="shape"):
        c.normalize(np.zeros((2, 3), dtype=np.uint16))
    tifffile.imwrite(
        tmp_path / "image.tif",
        np.zeros((4, 6), dtype=np.uint16),
        extratags=[(274, "H", 1, 6, False)],
    )
    with pytest.raises(ValueError, match="orientation"):
        read_raw(tmp_path / "image.tif")


@pytest.mark.parametrize(
    "fields",
    [
        {"version": ""},
        {"evidence": ""},
        {"shape": (1, 6)},
        {"intrinsics": [[0] * 3] * 3},
        {"camera_from_imu": [[0] * 3] * 3},
        {"bias_rad_s": [0, 0]},
        {"timestamp_event": "host"},
        {"white_level": 100},
        {"read_variance": 0},
        {"max_imu_gap_s": float("nan")},
        {"image_domain": "unknown"},
        {"shutter": "rolling"},
    ],
)
def test_invalid_calibration(fields):
    with pytest.raises(ValueError):
        replace(calibration(), **fields)
