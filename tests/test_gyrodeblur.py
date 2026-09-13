"""Verbatim provenance, original architecture execution and inference contracts."""

import json
from types import SimpleNamespace

import pytest
import torch

from gyrorestore import gyrodeblur as g


def test_verbatim_sources_and_tamper(tmp_path, monkeypatch):
    origin = json.loads((g.VENDOR / "ORIGIN.json").read_text())
    for name in origin["files"]:
        assert g.verified_source(name)
    (tmp_path / "ORIGIN.json").write_text(json.dumps({"files": {"model.py": "0" * 64}}))
    (tmp_path / "model.py").write_text("changed")
    monkeypatch.setattr(g, "VENDOR", tmp_path)
    with pytest.raises(ValueError, match="source checksum"):
        g.verified_source("model.py")


def test_original_network_and_strict_checkpoint_loading(tmp_path, monkeypatch):
    model = g.network().eval()
    image, field = torch.rand(3, 16, 16), torch.zeros(16, 8, 8)
    with torch.no_grad():
        expected = model(image[None], field[None], field[None], 100)[0]
    torch.testing.assert_close(g.predict(model, image, field), expected, rtol=0, atol=0)
    checkpoint = tmp_path / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    with pytest.raises(ValueError, match="checkpoint checksum"):
        g.load_network(checkpoint)
    monkeypatch.setattr(g, "CHECKPOINT_SHA256", g.sha256(checkpoint))
    loaded = g.load_network(checkpoint)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    torch.testing.assert_close(g.predict(loaded, image, field), expected, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["channels", "size", "field", "dtype", "nan_image", "nan_field"])
def test_predict_contract(case):
    image, field = torch.zeros(3, 16, 16), torch.zeros(16, 8, 8)
    if case == "channels":
        image = image[:1]
    elif case == "size":
        image = image[:, :15]
    elif case == "field":
        field = field[:15]
    elif case == "dtype":
        field = field.double()
    elif case == "nan_image":
        image[0, 0, 0] = float("nan")
    else:
        field[0, 0, 0] = float("nan")
    model = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
    with pytest.raises(ValueError, match="require finite"):
        g.predict(model, image, field)


def test_nonfinite_output():
    class Broken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, image, *args):
            return image * float("nan")

    with pytest.raises(ValueError, match="nonfinite"):
        g.predict(Broken(), torch.zeros(3, 8, 8), torch.zeros(16, 4, 4))


def test_released_checkpoint_cpu_mps(tmp_path):
    """Optional asset integration test: set GYRODEBLUR_CHECKPOINT to the published weights."""
    import os

    path = os.environ.get("GYRODEBLUR_CHECKPOINT")
    if path is None:
        pytest.skip("published weights remain external; set GYRODEBLUR_CHECKPOINT")
    torch.manual_seed(712)
    model = g.load_network(path)
    image, field = torch.rand(3, 64, 64), torch.rand(16, 32, 32) * 2 - 1
    result = g.predict(model, image, field)
    with torch.inference_mode():
        direct = model(image[None], field[None], field[None], 100)[0]
    torch.testing.assert_close(result, direct, rtol=0, atol=1e-6)
    assert (result - g.predict(model, image, torch.zeros_like(field))).abs().max() > 1e-5
    if torch.backends.mps.is_available():
        accelerated = g.predict(
            g.load_network(path, device="mps"), image.to("mps"), field.to("mps")
        )
        torch.testing.assert_close(accelerated.cpu(), result, atol=1e-5, rtol=0)
