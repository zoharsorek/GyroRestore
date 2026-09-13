"""Frozen split construction, honest metrics and interrupted scalar-training replay."""

import json

import pytest
import torch
from torch import nn

from gyrorestore import penalty_study as s


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.9))

    def forward(self, x):
        return x * self.weight


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(
        s,
        "CONFIG",
        {
            **s.CONFIG,
            "size": 16,
            "epochs": 2,
            "stages": 2,
            "train_seeds": [71000],
            "validation_seeds": [72000],
            "evaluation_seeds": [73000],
            "shared_grid": [1.0],
        },
    )
    monkeypatch.setattr(s, "load_stages", lambda *a, **k: [Prior(), Prior()])


def test_train_selection_and_exact_resume(tmp_path, small):
    full = s.run("weights", tmp_path / "full", device="cpu")
    paused = s.run("weights", tmp_path / "paused", device="cpu", stop_after_epochs=1)
    assert paused["status"] == "paused"
    replay = s.run(
        "weights", tmp_path / "replay", device="cpu", resume=tmp_path / "paused/checkpoint.pt"
    )
    assert full["learned_multipliers"] == replay["learned_multipliers"]
    for mode in full["evaluations"]:
        assert full["evaluations"][mode]["mean_mse"] == replay["evaluations"][mode]["mean_mse"]
    state = torch.load(tmp_path / "full/checkpoint.pt", weights_only=True)
    assert state["theta"].shape == (2,) and len(state["history"]) == 2
    assert json.loads((tmp_path / "full/report.json").read_text())["status"] == "complete"
    with pytest.raises(ValueError, match="advance"):
        s.run("weights", tmp_path / "same", device="cpu", resume=tmp_path / "full/checkpoint.pt")
    state["checkpoint_sha256"] = "changed"
    torch.save(state, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="differs"):
        s.run("weights", tmp_path / "bad", device="cpu", resume=tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="budget"):
        s.run("weights", tmp_path / "none", stop_after_epochs=0)


def test_failure_scores_and_small_support(small):
    data = s.pairs([73000], "cpu")

    def broken(*args, **kwargs):
        raise RuntimeError("fixture failure")

    report = s.evaluate(broken, data)
    assert report["failures"] == 1 and report["rows"][0]["id"] == 73000
    op = data[0][-1]
    op.mask.zero_()
    op.mask[8, 8] = True
    with pytest.raises(ValueError, match="SSIM"):
        s.evaluate(broken, data)


def test_training_failures(tmp_path, small, monkeypatch):
    original = s.evaluate
    monkeypatch.setattr(s, "evaluate", lambda *a, **k: {"failures": 1})
    with pytest.raises(RuntimeError, match="not started"):
        s.run("weights", tmp_path / "initial", device="cpu")
    calls = []

    def fail_later(*a, **k):
        calls.append(1)
        return original(*a, **k) if len(calls) == 1 else {"failures": 1}

    monkeypatch.setattr(s, "evaluate", fail_later)
    with pytest.raises(RuntimeError, match="validation failed"):
        s.run("weights", tmp_path / "later", device="cpu")
    monkeypatch.setattr(s, "evaluate", original)
    forward = s.PenaltyHQS.forward

    def bad_gradient(self, *a, **k):
        self.theta.register_hook(lambda grad: grad * float("nan"))
        return forward(self, *a, **k)

    monkeypatch.setattr(s.PenaltyHQS, "forward", bad_gradient)
    with pytest.raises(RuntimeError, match="penalty gradients"):
        s.run("weights", tmp_path / "gradient", device="cpu")


def test_epoch_zero_is_kept_when_training_does_not_improve(tmp_path, small, monkeypatch):
    original = s.evaluate
    calls = []

    def scores(*a, **k):
        result = original(*a, **k)
        calls.append(1)
        if len(calls) == 1:
            result["mean_mse"] = 0.0
        return result

    monkeypatch.setattr(s, "evaluate", scores)
    report = s.run("weights", tmp_path / "no_improvement", device="cpu")
    assert report["best_epoch"] == 0 and report["learned_multipliers"] == [1.0, 1.0]
