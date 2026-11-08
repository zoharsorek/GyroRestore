"""Evidence arithmetic, quantization intervals and portable integrity checks."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s67_bundle import SCHEMA, increments, load_case, moments, quantization_screen, sha256


def test_stage_accounting_and_rgb_moments():
    x = torch.tensor([0.3, 0.7]).reshape(1, 1, 2).expand(3, -1, -1)
    y = torch.tensor([0.4, 0.6]).reshape(1, 1, 2).expand(3, -1, -1)
    z = y + 0.01
    terms = increments(x, dict(colour=y, noise=z))
    torch.testing.assert_close(sum(terms.values()), z.double() - x.double(), atol=0, rtol=0)
    mask = torch.tensor([[True, False]])
    stats = moments(terms["noise"], mask)
    assert stats["pixels"] == 1
    assert stats["channels"]["R"]["bias"] == pytest.approx(0.01, abs=2e-8)
    with pytest.raises(ValueError):
        increments(x, dict(bad=y[:, :, :1]))
    with pytest.raises(ValueError):
        moments(x, mask.float())
    assert moments(x, ~torch.ones_like(mask))["rmse"] is None


def test_quantization_intervals_do_not_fit_brightness():
    y = torch.full((3, 32, 32), 100 / 255)
    predicted = y + 0.5 / 255
    mask = torch.ones(32, 32, dtype=torch.bool)
    assert quantization_screen(predicted, y, mask)["exploratory_pass"]
    assert quantization_screen(predicted, y, mask)["exact_uint8_rgb_fraction"] == 1
    predicted[0] = y[0] + 3 / 255
    assert not quantization_screen(predicted, y, mask)["exploratory_pass"]
    assert quantization_screen(predicted, y, ~mask)["exploratory_pass"] is None
    with pytest.raises(ValueError):
        quantization_screen(predicted, y, mask, step=0)


def test_loader_checks_schema_hash_and_case_identity(tmp_path):
    path = tmp_path / "case.pt"
    torch.save(dict(case=7, schema=SCHEMA, x=torch.ones(3, 2, 2)), path)
    manifest = dict(schema=SCHEMA, cases={"7": dict(path="case.pt", sha256=sha256(path))})
    meta = tmp_path / "manifest.json"
    meta.write_text(json.dumps(manifest))
    assert load_case(tmp_path, 7)["x"].sum() == 12
    manifest["schema"] = "unknown"
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported"):
        load_case(tmp_path, 7)
    manifest["schema"] = SCHEMA
    torch.save(dict(case=8, schema=SCHEMA), path)
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum"):
        load_case(tmp_path, 7)
    manifest["cases"]["7"]["sha256"] = sha256(path)
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        load_case(tmp_path, 7)
