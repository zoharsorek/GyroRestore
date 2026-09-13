"""Public asset retrieval does not mistake error pages for data or redownload valid files."""

import io

import numpy as np
import pytest
from PIL import Image

from gyrorestore import public_asset as p


def test_png_atomic_transfer_and_reuse(tmp_path, monkeypatch):
    stream = io.BytesIO()
    Image.new("RGB", (8, 6)).save(stream, format="PNG")
    calls = []

    def response(*args, **kwargs):
        calls.append(args)
        return io.BytesIO(stream.getvalue())

    monkeypatch.setattr(p, "urlopen", response)
    target = tmp_path / "file.png"
    first = p.fetch("https://example.org/asset", target, kind="png")
    assert first == p.fetch("https://example.org/asset", target, kind="png")
    assert len(calls) == 1 and first["shape"] == [8, 6]
    assert not target.with_suffix(".png.part").exists()


@pytest.mark.parametrize("payload", [b"<html>download failed</html>", None])
def test_invalid_png_not_promoted(tmp_path, monkeypatch, payload):
    if payload is None:
        image = io.BytesIO()
        Image.new("RGB", (4, 4)).save(image, format="JPEG")
        payload = image.getvalue()
    monkeypatch.setattr(p, "urlopen", lambda *a, **k: io.BytesIO(payload))
    target = tmp_path / "bad.png"
    with pytest.raises((OSError, ValueError)):
        p.fetch("https://example.org/asset", target, kind="png")
    assert not target.exists()


def test_npy_validation_and_kind_rejection(tmp_path, monkeypatch):
    for name, array, valid in [
        ("good", np.zeros((4, 6, 16), np.float32), True),
        ("bad", np.full((4, 6, 16), np.nan, np.float32), False),
    ]:
        stream = io.BytesIO()
        np.save(stream, array)
        payload = stream.getvalue()
        monkeypatch.setattr(p, "urlopen", lambda *a, data=payload, **k: io.BytesIO(data))
        target = tmp_path / f"{name}.npy"
        if valid:
            assert p.fetch("https://example.org/asset", target, kind="npy")["shape"] == [4, 6, 16]
        else:
            with pytest.raises(ValueError, match="finite"):
                p.fetch("https://example.org/asset", target, kind="npy")
            assert not target.exists()
    with pytest.raises(ValueError, match="kind"):
        p.fetch("https://example.org/asset", tmp_path / "bad", kind="html")


@pytest.mark.parametrize("status", [500, 403, None])
def test_bounded_transient_retries_without_permission_retries(tmp_path, monkeypatch, status):
    from urllib.error import HTTPError

    attempts, waits = [], []

    def fail(*args, **kwargs):
        attempts.append(1)
        if status is None:
            raise TimeoutError("temporary timeout")
        raise HTTPError("https://example.org/asset", status, "fixture", {}, None)

    monkeypatch.setattr(p, "urlopen", fail)
    monkeypatch.setattr(p, "sleep", waits.append)
    target = tmp_path / "asset.png"
    with pytest.raises((HTTPError, TimeoutError)):
        p.fetch("https://example.org/asset", target, kind="png")
    assert len(attempts) == (1 if status == 403 else 3)
    assert waits == ([] if status == 403 else [1, 2])
    assert not target.exists()


def test_transient_error_then_valid_asset(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    buffer = io.BytesIO()
    Image.new("RGB", (3, 2)).save(buffer, format="PNG")
    attempts = []

    def response(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise HTTPError("https://example.org/asset", 503, "temporary", {}, None)
        return io.BytesIO(buffer.getvalue())

    monkeypatch.setattr(p, "urlopen", response)
    monkeypatch.setattr(p, "sleep", lambda seconds: None)
    result = p.fetch("https://example.org/asset", tmp_path / "asset.png", kind="png")
    assert result["shape"] == [3, 2] and len(attempts) == 2
