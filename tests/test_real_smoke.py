"""Uncalibrated execution cannot promote data to physical validation."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from gyrorestore import real_smoke as s


def capture(root):
    root.mkdir()
    (root / "camera_timestamps.csv").write_text(
        "frame_number,system_time_ns,hardware_timestamp_ns,exposure_duration_ns\n"
        "1,1000000000,1000,190000000\n"
    )
    with (root / "imu_yost.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system_time_ns"])
        for tick in range(0, 201000, 500):
            writer.writerow([1000000000 + tick * 1000, "packet", f"[{tick},[0,0,0],[0,0,0]]"])
    tifffile.imwrite(root / "frame_000001.tiff", np.full((16, 24), 30000, np.uint16))


@pytest.mark.parametrize("converged", [False, True])
def test_smoke_outputs_and_failure_retained(tmp_path, monkeypatch, converged):
    root = tmp_path / "capture"
    capture(root)
    monkeypatch.setattr(s, "load_drunet", lambda *a, **k: object())
    monkeypatch.setattr(s, "denoise", lambda model, image, sigma: image)
    original = s.restore_pnp

    def solve(*a, **k):
        result = original(*a, **k)
        return SimpleNamespace(
            image=result.image, solves=[SimpleNamespace(converged=converged)] * 8
        )

    monkeypatch.setattr(s, "restore_pnp", solve)
    report = s.run(root, "weights", tmp_path / "out", size=8, device="cpu")
    assert report["status"] == ("passed" if converged else "failed")
    assert report["crop_xywh"] == [8, 4, 8, 8]
    assert report["raw_unchanged"] and not report["eligible_for_quality_claim"]
    assert report["reference_metrics"] is None
    assert report["assumptions"]["intrinsics"][0][2] == 4
    assert tifffile.imread(tmp_path / "out/restored.tiff").shape == (8, 8)
    assert json.loads((tmp_path / "out/report.json").read_text()) == report


def test_shape_and_gap_rejection(tmp_path):
    root = tmp_path / "capture"
    capture(root)
    with pytest.raises(ValueError, match="Mono16"):
        s.run(root, "weights", tmp_path / "out", size=32)
    path = root / "imu_yost.csv"
    rows = path.read_text().splitlines()
    path.write_text("\n".join([rows[0], *rows[1::20]]) + "\n")
    with pytest.raises(ValueError, match="gap limit"):
        s.run(root, "weights", tmp_path / "out", size=8)
