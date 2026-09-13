"""G0/G4 integration: a calibrated image reaches the physical solver and saved artifacts."""

import json

import numpy as np
import pytest
import tifffile
from test_intake import calibration, capture

from gyrorestore.intake import inventory
from gyrorestore.restore import restore


def setup(root, *, calibrated=True):
    capture(root)
    manifest = inventory(
        root, identity={"split": "development"}, calibration=calibration() if calibrated else None
    )
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("method", ["tikhonov", "tv", "wiener", "separable"])
def test_restore_writes_declared_outputs(tmp_path, method):
    root = tmp_path / "raw"
    manifest = setup(root)
    out = tmp_path / method
    report = restore(root, manifest, 7, out, method=method, steps=3, samples=4)
    assert report["status"] == "complete" and report["calibration_version"] == "fixture-v1"
    assert report["reference_metrics"] is None
    assert tifffile.imread(out / "restored.tiff").dtype == np.float32
    assert tifffile.imread(out / "preview.tiff").dtype == np.uint8
    assert tifffile.imread(out / "mask.tiff").dtype == np.uint8
    assert json.loads((out / "report.json").read_text()) == report
    with pytest.raises(FileExistsError):
        restore(root, manifest, 7, out, method=method, steps=3)


def test_refuse_unknown_calibration_and_tampered_manifest(tmp_path):
    root = tmp_path / "raw"
    manifest = setup(root, calibrated=False)
    with pytest.raises(ValueError, match="calibration"):
        restore(root, manifest, 7, tmp_path / "unknown")
    manifest = setup(root)
    with pytest.raises(ValueError, match="frame"):
        restore(root, manifest, 99, tmp_path / "missing")
    with pytest.raises(ValueError, match="method"):
        restore(root, manifest, 7, tmp_path / "method", method="unknown")
    record = json.loads(manifest.read_text())
    record["frames"][0]["hardware_ns"] += 1
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="metadata"):
        restore(root, manifest, 7, tmp_path / "mismatch")
    manifest = setup(root)
    (root / "frame_000007.tiff").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        restore(root, manifest, 7, tmp_path / "tampered")


def test_ineligible_and_path_escape(tmp_path):
    root = tmp_path / "raw"
    manifest = setup(root)
    record = json.loads(manifest.read_text())
    record["frames"][0]["eligible"] = False
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="eligible"):
        restore(root, manifest, 7, tmp_path / "ineligible")
    record["frames"][0]["eligible"] = True
    record["frames"][0]["image"]["path"] = "../outside.tiff"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="inside"):
        restore(root, manifest, 7, tmp_path / "escape")


def test_recheck_clock_gaps_and_nonfinite_solver(tmp_path, monkeypatch):
    import importlib
    from types import SimpleNamespace

    import torch

    root = tmp_path / "raw"
    manifest = setup(root)
    record = json.loads(manifest.read_text())
    record["calibration"]["max_imu_gap_s"] = 0.0001
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="gap"):
        restore(root, manifest, 7, tmp_path / "gap")
    manifest = setup(root)
    module = importlib.import_module("gyrorestore.restore")
    monkeypatch.setattr(
        module,
        "tikhonov",
        lambda *a, **k: SimpleNamespace(image=torch.full((1, 4, 6), float("nan"))),
    )
    with pytest.raises(ValueError, match="nonfinite"):
        restore(root, manifest, 7, tmp_path / "nonfinite")


def test_learned_restore_and_incompatible_checkpoints(tmp_path):
    import torch
    from test_experiment import small_config

    from gyrorestore.experiment import train

    root = tmp_path / "raw"
    manifest = setup(root)
    train(small_config(epochs=1, train_samples=1), tmp_path / "training")
    checkpoint = tmp_path / "training/model.pt"
    report = restore(
        root, manifest, 7, tmp_path / "learned", method="learned", checkpoint=checkpoint
    )
    assert len(report["diagnostics"]["checkpoint_sha256"]) == 64
    with pytest.raises(ValueError, match="explicit checkpoint"):
        restore(root, manifest, 7, tmp_path / "missing_weights", method="learned")
    state = torch.load(checkpoint, weights_only=True)
    state["config"]["uncertainty"] = "structured"
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="covariance"):
        restore(
            root, manifest, 7, tmp_path / "unknown_cov", method="learned", checkpoint=checkpoint
        )
    state["format_version"] = 99
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="checkpoint version"):
        restore(
            root, manifest, 7, tmp_path / "bad_version", method="learned", checkpoint=checkpoint
        )
    record = json.loads(manifest.read_text())
    record["format_version"] = 99
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="manifest version"):
        restore(root, manifest, 7, tmp_path / "bad_manifest")


def test_dpir_restoration_path_and_rgb_rejection(tmp_path, monkeypatch):
    import importlib

    from gyrorestore.drunet import DRUNet

    module = importlib.import_module("gyrorestore.restore")
    model = DRUNet(widths=(2, 4, 8, 16), blocks=2).eval()
    monkeypatch.setattr(module, "load_drunet", lambda *a, **k: model)
    root = tmp_path / "raw"
    manifest = setup(root)
    report = restore(root, manifest, 7, tmp_path / "dpir", method="dpir", checkpoint="fixture")
    assert len(report["diagnostics"]["solves"]) == 8
    assert len(report["diagnostics"]["noise_levels"]) == 8
    assert "spatial adaptation" in report["diagnostics"]["method"]
    with pytest.raises(ValueError, match="explicit checkpoint"):
        restore(root, manifest, 7, tmp_path / "no_weights", method="dpir")
    image_path = root / "frame_000007.tiff"
    tifffile.imwrite(
        image_path, np.repeat(tifffile.imread(image_path)[..., None], 3, axis=2), photometric="rgb"
    )
    manifest.write_text(json.dumps(inventory(root, identity={}, calibration=calibration())))
    with pytest.raises(ValueError, match="grayscale"):
        restore(root, manifest, 7, tmp_path / "rgb", method="dpir", checkpoint="fixture")


def test_published_motion_path(tmp_path):
    root = tmp_path / "raw"
    manifest = setup(root)
    report = restore(root, manifest, 7, tmp_path / "gyro", motion_source="gyrodeblurnet", steps=3)
    assert report["samples"] == 9 and report["motion_source"] == "gyrodeblurnet"
    assert np.load(tmp_path / "gyro/camera_motion_field.npy").shape == (2, 3, 16)
    with pytest.raises(ValueError, match="motion source"):
        restore(root, manifest, 7, tmp_path / "bad", motion_source="bad")
