"""Published source integrity, bank selection and immutable stage loading."""

import json

import numpy as np
import pytest
import torch

from gyrorestore import ircnn as i


def test_original_source_and_strict_bank(tmp_path, monkeypatch):
    origin = json.loads((i.VENDOR / "ORIGIN.json").read_text())
    for name, digest in origin["files"].items():
        assert i.sha256(i.VENDOR / name) == digest
    model = i.original_definitions()()
    path = tmp_path / "bank.pt"
    torch.save({"0": model.state_dict()}, path)
    with pytest.raises(ValueError, match="checkpoint checksum"):
        i.load_stages(path, [2 / 255])
    monkeypatch.setattr(i, "CHECKPOINT_SHA256", i.sha256(path))
    stages = i.load_stages(path, [2 / 255, 2 / 255])
    assert stages[0] is not stages[1]
    assert not any(p.requires_grad for p in stages.parameters())
    x = torch.rand(1, 1, 16, 16, requires_grad=True)
    torch.testing.assert_close(stages[0](x), model(x))
    stages[1](stages[0](x)).sum().backward()
    assert x.grad.isfinite().all()
    (tmp_path / "basicblock.py").write_text("changed")
    (tmp_path / "ORIGIN.json").write_text(json.dumps(origin))
    monkeypatch.setattr(i, "VENDOR", tmp_path)
    with pytest.raises(ValueError, match="source checksum"):
        i.original_definitions()


@pytest.mark.parametrize("levels", [[], [np.nan], [0], [51 / 255]])
def test_noise_schedule_rejection(levels):
    with pytest.raises(ValueError):
        i.load_stages("unused", levels)
