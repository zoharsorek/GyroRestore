"""Forward diagnosis with known motion, exact timestamps and immutable input bindings."""

import json

import numpy as np
import pytest
from PIL import Image

from gyrorestore import input_audit as a
from gyrorestore.motion_field import MotionField


def fixture(tmp_path):
    samples = []
    for number in [1, 2]:
        record = {"id": f"{number:06d}"}
        for kind in ["sharp", "blur", "field"]:
            p = tmp_path / f"{number}-{kind}"
            if kind == "field":
                p = p.with_suffix(".npy")
                np.save(p, np.zeros((8, 8, 16), np.float32))
            else:
                p = p.with_suffix(".png")
                Image.fromarray(np.full((16, 16, 3), 100, np.uint8)).save(p)
            record[kind] = {"path": p.name, "sha256": a.sha256(p)}
        samples.append(record)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}))
    gyro = tmp_path / "gyro.txt"
    gyro.write_text("\n".join(f"{1700000000000000000 + i * 5000000} 0 0 0" for i in range(12)))
    starts = tmp_path / "starts.txt"
    starts.write_text("0\n1\n")
    return manifest, gyro, starts


def test_fixed_cyclic_ids_zero_motion_and_provenance(tmp_path):
    manifest, gyro, starts = fixture(tmp_path)
    times, _ = a.read_gyro(gyro)
    assert times[1] - times[0] == 5000000
    report = a.run(manifest, gyro, starts, tmp_path / "out")
    assert [r["shuffled_id"] for r in report["rows"]] == ["000002", "000001"]
    assert report["source_hashes"] and report["gyro_sha256"] == a.sha256(gyro)
    for row in report["rows"]:
        assert row["failure"] is None and row["exposure_seconds"] == pytest.approx(0.05)
        assert row["mean_vector_difference_px"] < 1e-10
        assert all(s["rmse"] < 1e-6 for s in row["forward"].values())
    assert len((tmp_path / "out/cases.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("content", ["", "1 2 3", "2 0 0 0\n1 0 0 0", "1 nan 0 0"])
def test_invalid_raw_gyro(tmp_path, content):
    p = tmp_path / "bad.txt"
    p.write_text(content)
    with pytest.raises(ValueError, match="require"):
        a.read_gyro(p)


def test_manifest_bounds_and_asset_corruption(tmp_path):
    manifest, gyro, starts = fixture(tmp_path)
    spec = json.loads(manifest.read_text())
    original = manifest.read_text()
    spec["samples"] = spec["samples"][:1]
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="sorted"):
        a.run(manifest, gyro, starts, tmp_path / "bad")
    manifest.write_text(original)
    starts.write_text("0\n")
    with pytest.raises(ValueError, match="record"):
        a.run(manifest, gyro, starts, tmp_path / "bad")
    starts.write_text("0\n12\n")
    with pytest.raises(ValueError, match="slice"):
        a.run(manifest, gyro, starts, tmp_path / "bad")
    starts.write_text("0\n1\n")
    (tmp_path / "1-blur.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        a.run(manifest, gyro, starts, tmp_path / "bad")


def test_geometric_failure_retained_per_id(tmp_path):
    manifest, gyro, starts = fixture(tmp_path)
    spec = json.loads(manifest.read_text())
    p = tmp_path / "1-sharp.png"
    Image.fromarray(np.zeros((12, 16, 3), np.uint8)).save(p)
    spec["samples"][0]["sharp"]["sha256"] = a.sha256(p)
    manifest.write_text(json.dumps(spec))
    report = a.run(manifest, gyro, starts, tmp_path / "out")
    assert "geometries" in report["rows"][0]["failure"]
    assert report["rows"][1]["failure"] is None


def test_known_translation_predicts_blur_better_than_identity():
    shape = (24, 32)
    poses = np.repeat(np.eye(3)[None], 9, axis=0)
    poses[:, 0, 2] = np.linspace(-2, 2, 9)
    field = MotionField(np.zeros((12, 16, 16), np.float32), poses, shape)
    identity = MotionField(field.vectors, np.repeat(np.eye(3)[None], 9, axis=0), shape)
    sharp = np.tile(np.arange(32) % 2, (24, 1)).astype(np.float32)
    # Independent scalar interpolation at each observation coordinate.
    weights = np.array([0.5] + [1.0] * 7 + [0.5]) / 8
    observed = sum(
        w * np.tile(np.interp(np.arange(32) - dx, np.arange(32), sharp[0]), (24, 1))
        for w, dx in zip(weights, poses[:, 0, 2], strict=True)
    ).astype(np.float32)
    scores, fraction = a.forward_metrics({"matching": field, "identity": identity}, sharp, observed)
    assert 0 < fraction < 1
    assert scores["matching"]["rmse"] < 1e-6
    assert scores["identity"]["rmse"] > 0.1
    assert (
        scores["matching"]["regions"]["full"]["pixels"]
        == scores["identity"]["regions"]["full"]["pixels"]
    )
