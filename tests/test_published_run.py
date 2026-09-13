"""Frozen IDs, checksums, error retention and post-inference scoring."""

import json

import numpy as np
import pytest
from PIL import Image

from gyrorestore import published_run as p


def assets(tmp_path):
    Image.fromarray(np.full((16, 16, 3), 100, np.uint8)).save(tmp_path / "blur.png")
    Image.fromarray(np.full((16, 16, 3), 101, np.uint8)).save(tmp_path / "sharp.png")
    np.save(tmp_path / "field.npy", np.zeros((8, 8, 16), np.float32))
    row = {
        k: {"path": v, "sha256": p.sha256(tmp_path / v)}
        for k, v in {"blur": "blur.png", "sharp": "sharp.png", "field": "field.npy"}.items()
    }
    spec = {"samples": [{"id": "one", **row}]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(spec))
    return path, spec


@pytest.mark.parametrize("failure", [False, True])
def test_streaming_scores(tmp_path, monkeypatch, failure):
    path, _ = assets(tmp_path)
    monkeypatch.setattr(p, "load_network", lambda *a, **k: object())

    def infer(model, image, field):
        assert image.shape == (3, 16, 16) and field.shape == (16, 8, 8)
        if failure:
            raise RuntimeError("fixture failure")
        return image

    monkeypatch.setattr(p, "predict", infer)
    report = p.run(path, "checkpoint", tmp_path / "output")
    assert report["failures"] == int(failure) and report["samples"] == 1
    row = json.loads((tmp_path / "output/scores.jsonl").read_text())
    assert row["id"] == "one" and row["used_input_fallback"] == failure
    assert report["mean_psnr_db"] == pytest.approx(48.1308036087)


def test_bad_ids_checksum_and_perfect_result(tmp_path, monkeypatch):
    path, spec = assets(tmp_path)
    monkeypatch.setattr(p, "load_network", lambda *a, **k: object())
    monkeypatch.setattr(p, "predict", lambda model, image, field: image)
    spec["samples"] *= 2
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="unique"):
        p.run(path, "ckpt", tmp_path / "bad_ids")
    spec["samples"] = spec["samples"][:1]
    spec["samples"][0]["sharp"] = spec["samples"][0]["blur"]
    path.write_text(json.dumps(spec))
    assert p.run(path, "ckpt", tmp_path / "perfect")["mean_psnr_db"] is None
    (tmp_path / "blur.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        p.run(path, "ckpt", tmp_path / "tampered")


def test_prepare_exact_ids_and_hashes(tmp_path):
    import shutil

    assets(tmp_path)
    for folder, name in [
        ("avg_blur", "blur.png"),
        ("sharp", "sharp.png"),
        ("camera_motion_field", "field.npy"),
    ]:
        (tmp_path / folder).mkdir()
        shutil.copyfile(tmp_path / name, tmp_path / folder / ("000001" + (tmp_path / name).suffix))
        (tmp_path / folder / ("._000001" + (tmp_path / name).suffix)).write_bytes(b"AppleDouble")
    with pytest.raises(ValueError, match="split count"):
        p.prepare(tmp_path, tmp_path / "full.json")
    p.prepare(tmp_path, tmp_path / "frozen.json", expected_count=1)
    spec = json.loads((tmp_path / "frozen.json").read_text())
    assert spec["samples"][0]["id"] == "000001" and spec["scope"] == "subset smoke only"
    assert spec["samples"][0]["blur"]["sha256"] == p.sha256(tmp_path / "blur.png")


@pytest.mark.parametrize("kind", ["blur", "sharp"])
def test_no_silent_grayscale_conversion(tmp_path, monkeypatch, kind):
    path, spec = assets(tmp_path)
    image_path = tmp_path / f"{kind}.png"
    Image.fromarray(np.zeros((16, 16), np.uint8)).save(image_path)
    spec["samples"][0][kind]["sha256"] = p.sha256(image_path)
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(p, "load_network", lambda *a, **k: object())
    monkeypatch.setattr(p, "predict", lambda model, image, field: image)
    with pytest.raises(ValueError, match="stored RGB"):
        p.run(path, "weights", tmp_path / "result")


def test_resume_retains_predictions_and_checks_binding(tmp_path, monkeypatch):
    path, spec = assets(tmp_path)
    monkeypatch.setattr(p, "load_network", lambda *a, **k: object())
    calls = []
    monkeypatch.setattr(p, "predict", lambda m, x, f: calls.append(1) or x)
    output = tmp_path / "run"
    first = p.run(path, "weights", output)
    assert p.run(path, "weights", output, resume=True) == first
    assert len(calls) == 1
    binding = output / "binding.json"
    original = binding.read_text()
    binding.write_text("{}")
    with pytest.raises(ValueError, match="binding"):
        p.run(path, "weights", output, resume=True)
    binding.write_text(original)
    prediction = output / "000000.npy"
    prediction.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="records"):
        p.run(path, "weights", output, resume=True)


def test_resume_after_interrupted_second_case(tmp_path, monkeypatch):
    path, spec = assets(tmp_path)
    spec["samples"].append({**spec["samples"][0], "id": "two"})
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(p, "load_network", lambda *a, **k: object())
    calls = []

    def interrupt(model, image, field):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return image

    monkeypatch.setattr(p, "predict", interrupt)
    output = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        p.run(path, "weights", output)
    assert len(list(output.glob("case-*.json"))) == 1
    monkeypatch.setattr(p, "predict", lambda m, x, f: x)
    report = p.run(path, "weights", output, resume=True)
    assert report["samples"] == 2 and report["failures"] == 0
