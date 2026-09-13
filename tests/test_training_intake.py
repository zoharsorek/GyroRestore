"""Training intake retains missing/corrupt inputs and identifies leakage candidates."""

import json

import numpy as np
import pytest
from PIL import Image

from gyrorestore.training_intake import inventory


def setup(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"ids": ["000001", "000002"], "samples": [{"id": "000001"}, {"id": "000002"}]})
    )
    starts, gyro = tmp_path / "starts.txt", tmp_path / "gyro.txt"
    starts.write_text("0\n10\n")
    gyro.write_text("\n".join(f"{i * 5000000} 0 0 0" for i in range(32)))
    for kind in ["sharp", "avg_blur", "sat_mask"]:
        (tmp_path / kind).mkdir()
        for identity in ["000001", "000002"]:
            Image.fromarray(np.full((8, 12, 3), 100, np.uint8)).save(
                tmp_path / kind / f"{identity}.png"
            )
    return manifest, tmp_path, starts, gyro


def test_complete_duplicate_and_touching_windows(tmp_path):
    args = setup(tmp_path)
    report = inventory(*args, expected_size=(12, 8))
    assert report["complete_cases"] == 2
    assert report["exact_sharp_duplicates"] == [["000001", "000002"]]
    assert report["overlapping_gyro_windows"] == [["000001", "000002"]]
    assert report["rows"][0]["gyro_span_seconds"] == pytest.approx(0.05)
    args[2].write_text("0\n11\n")
    Image.fromarray(np.zeros((8, 12, 3), np.uint8)).save(tmp_path / "sharp/000002.png")
    report = inventory(*args, expected_size=(12, 8))
    assert not report["exact_sharp_duplicates"] and not report["overlapping_gyro_windows"]


def test_missing_corrupt_and_wrong_spec_remain_visible(tmp_path):
    args = setup(tmp_path)
    (tmp_path / "sharp/000001.png").unlink()
    (tmp_path / "avg_blur/000001.png").write_bytes(b"broken")
    Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / "sat_mask/000002.png")
    report = inventory(*args, expected_size=(12, 8))
    assert report["complete_cases"] == 0
    assert report["rows"][0]["missing"] == ["sharp"]
    assert report["rows"][0]["errors"][0]["kind"] == "avg_blur"
    assert report["rows"][1]["errors"][0]["kind"] == "sat_mask"
    assert not report["exact_sharp_duplicates"]


def test_invalid_manifest_and_slice_rejected(tmp_path):
    args = setup(tmp_path)
    original = args[0].read_text()
    args[0].write_text(json.dumps({"ids": [], "samples": []}))
    with pytest.raises(ValueError, match="IDs"):
        inventory(*args)
    args[0].write_text(original)
    args[2].write_text("0\n30\n")
    with pytest.raises(ValueError, match="slice"):
        inventory(*args)
