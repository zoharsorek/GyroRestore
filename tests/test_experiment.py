import json
from pathlib import Path

import pytest
import torch

from gyrorestore import experiment
from gyrorestore.experiment import RunConfig, evaluate, example_seed, provenance, train


def small_config(**kwargs):
    args = dict(epochs=2, train_samples=2, eval_samples=1, size=12, width=4, stages=1, cg_steps=3)
    args.update(kwargs)
    return RunConfig(**args)


def test_seed_independence_and_protocol_packaging():
    seeds = {example_seed(3, split, i) for split in ("training", "evaluation") for i in range(50)}
    assert len(seeds) == 100
    assert example_seed(3, "training", 0) == example_seed(3, "training", 0)
    root = Path(__file__).resolve().parents[1]
    assert (root / "protocols/001-foundation.md").read_bytes() == (
        root / "src/gyrorestore/protocol.md"
    ).read_bytes()
    info = provenance()
    assert len(info["protocol_sha256"]) == 64
    assert "model.py" in info["source_sha256"]


def test_training_replay_determinism_and_no_overwrite(tmp_path):
    config = small_config()
    state = torch.random.get_rng_state().clone()
    first = train(config, tmp_path / "first")
    assert torch.equal(state, torch.random.get_rng_state())
    second = train(config, tmp_path / "second")
    assert first == second
    assert first["status"] == "complete"
    assert first["training_mse"][-1] < first["training_mse"][0]
    replay = evaluate(tmp_path / "first/model.pt", tmp_path / "evaluation.json")
    assert replay["evaluation"] == first["evaluation"]
    assert len(replay["checkpoint_sha256"]) == 64
    assert json.loads((tmp_path / "first/report.json").read_text()) == first
    with pytest.raises(FileExistsError):
        train(config, tmp_path / "first")
    with pytest.raises(FileExistsError):
        evaluate(tmp_path / "first/model.pt", tmp_path / "evaluation.json")


@pytest.mark.parametrize("mode", ["structured", "diagonal"])
def test_uncertainty_training_paths(tmp_path, mode):
    report = train(small_config(epochs=1, train_samples=1, uncertainty=mode), tmp_path / mode)
    assert report["status"] == "complete"
    assert report["evaluation"][0]["restored"]["mse"] > 0


def test_failure_report_and_invalid_checkpoint(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(experiment, "make_example", fail)
    with pytest.raises(RuntimeError):
        train(small_config(), tmp_path / "failed")
    report = json.loads((tmp_path / "failed/report.json").read_text())
    assert report["status"] == "failed" and "fixture failure" in report["error"]
    torch.save({"format_version": 99}, tmp_path / "unsupported.pt")
    with pytest.raises(ValueError, match="unsupported"):
        evaluate(tmp_path / "unsupported.pt", tmp_path / "out.json")


def test_nonfinite_training_is_reported(tmp_path, monkeypatch):
    from gyrorestore.model import UnrolledRestorer

    monkeypatch.setattr(UnrolledRestorer, "forward", lambda self, y, *args: y * float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        train(small_config(), tmp_path / "failed")
    assert json.loads((tmp_path / "failed/report.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"size": 1},
        {"seed": -1},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"uncertainty": "invalid"},
        {"initial_beta": 0},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        small_config(**kwargs)
