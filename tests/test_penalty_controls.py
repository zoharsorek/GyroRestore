"""Comparison controls use exactly the same IDs, targets and spatial masks."""

from types import SimpleNamespace

import pytest
import torch
from test_penalty_study import Prior

from gyrorestore import penalty_controls as c


@pytest.mark.parametrize("converged", [False, True])
def test_matched_controls(tmp_path, monkeypatch, converged):
    config = {**c.CONFIG, "evaluation_seeds": [73000, 73001], "stages": 2}
    monkeypatch.setattr(c, "CONFIG", config)
    monkeypatch.setattr(c, "load_stages", lambda *a, **k: [Prior(), Prior()])
    monkeypatch.setattr(c, "load_drunet", lambda *a, **k: object())
    monkeypatch.setattr(c, "denoise", lambda model, image, sigma: image * 0.9)
    original = c.restore_pnp

    def solve(*a, **kw):
        result = original(*a, **kw)
        return SimpleNamespace(
            image=result.image, solves=[SimpleNamespace(converged=converged, iterations=1)]
        )

    monkeypatch.setattr(c, "restore_pnp", solve)
    path = tmp_path / "selected.pt"
    state = {"config": config, "checkpoint_sha256": c.CHECKPOINT_SHA256, "theta": torch.zeros(2)}
    torch.save(state, path)
    report = c.run(
        path, "bank", "drunet", tmp_path / "report.json", shared_multiplier=1, device="cpu"
    )
    assert len(report["results"]) == 6
    for method in report["results"].values():
        assert [r["id"] for r in method["rows"]] == [73000, 73001]
    assert report["results"]["dpir"]["failures"] == (0 if converged else 2)
    state["checkpoint_sha256"] = "wrong"
    torch.save(state, path)
    with pytest.raises(ValueError, match="selected"):
        c.run(path, "bank", "drunet", tmp_path / "bad.json", shared_multiplier=1, device="cpu")
