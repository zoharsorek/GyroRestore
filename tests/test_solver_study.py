"""Frozen diagnostic execution and rejection of a disagreeing independent renderer."""

import json

import numpy as np
import pytest

from gyrorestore import solver_study as s


def test_bounded_study_and_all_case_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(
        s,
        "CONFIG",
        {**s.CONFIG, "seeds": [91000], "sizes": [16], "multipliers": [1.0], "budgets": [1, 100]},
    )
    monkeypatch.setattr(s.torch.backends.mps, "is_available", lambda: False)
    report = s.run(tmp_path / "run")
    assert report["smallest_all_case_cap"] == 100
    assert len(report["rows"]) == 4 and len(report["dense_references"]) == 1
    assert json.loads((tmp_path / "run/report.json").read_text())["source_hashes"]
    monkeypatch.setitem(s.CONFIG, "budgets", [1])
    assert s.run(tmp_path / "insufficient")["smallest_all_case_cap"] is None
    monkeypatch.setattr(s, "dense_reference", lambda *a: np.zeros((256, 256)))
    with pytest.raises(RuntimeError, match="parity"):
        s.run(tmp_path / "bad")


def test_large_grid_and_accelerator_dispatch(tmp_path, monkeypatch):
    """Mock device transfer for CPU CI; real MPS evidence lives in the study report."""
    monkeypatch.setattr(
        s,
        "CONFIG",
        {**s.CONFIG, "seeds": [91000], "sizes": [20], "multipliers": [1.0], "budgets": [100]},
    )
    monkeypatch.setattr(s.torch.backends.mps, "is_available", lambda: True)
    selected = []
    monkeypatch.setattr(s, "select_device", selected.append)
    original = s.torch.Tensor.to

    def transfer(self, *args, **kwargs):
        args = tuple("cpu" if isinstance(a, str) and a == "mps" else a for a in args)
        if kwargs.get("device") == "mps":
            kwargs["device"] = "cpu"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(s.torch.Tensor, "to", transfer)
    report = s.run(tmp_path / "large")
    assert selected == ["mps"] and len(report["rows"]) == 3
    assert not report["dense_references"]
    assert report["rows"][-1]["device"] == "mps"
