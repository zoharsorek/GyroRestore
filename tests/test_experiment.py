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
    assert (root / "protocols/002-data-and-benchmarks.md").read_bytes() == (
        root / "src/gyrorestore/protocol002.md"
    ).read_bytes()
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


def test_resume_exact_optimizer_sampler_and_weights(tmp_path):
    config = small_config(epochs=3, train_samples=3)
    full = train(config, tmp_path / "full")
    part = train(config, tmp_path / "part", stop_after_epochs=1)
    assert part["status"] == "paused"
    resumed = train(config, tmp_path / "resumed", resume=tmp_path / "part/checkpoint.pt")
    assert full["training_mse"] == resumed["training_mse"]
    assert full["evaluation"] == resumed["evaluation"]
    a = torch.load(tmp_path / "full/model.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/model.pt", weights_only=True)
    for key in a["state_dict"]:
        torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key], atol=0, rtol=0)
    assert len(resumed["resume_sha256"]) == 64
    with pytest.raises(ValueError, match="unfinished"):
        train(config, tmp_path / "finished", resume=tmp_path / "full/checkpoint.pt")
    with pytest.raises(ValueError, match="configuration"):
        train(small_config(epochs=4), tmp_path / "wrong", resume=tmp_path / "part/checkpoint.pt")
    a["provenance"]["source_sha256"] = {}
    torch.save(a, tmp_path / "changed.pt")
    with pytest.raises(ValueError, match="source"):
        train(config, tmp_path / "changed", resume=tmp_path / "changed.pt")


def test_old_checkpoint_and_alternative_algorithm(tmp_path):
    config = small_config(algorithm="pg", epochs=1, train_samples=1)
    report = train(config, tmp_path / "pg")
    assert report["evaluation"][0]["stages"][0]["algorithm"] == "pg"
    state = torch.load(tmp_path / "pg/model.pt", weights_only=True)
    state["format_version"] = 1
    torch.save(state, tmp_path / "old.pt")
    assert evaluate(tmp_path / "old.pt", tmp_path / "old.json")["status"] == "complete"
    with pytest.raises(ValueError, match="resume"):
        train(config, tmp_path / "oldresume", resume=tmp_path / "old.pt")


@pytest.mark.parametrize("kwargs", [{"stop_after_epochs": 0}, {"stop_after_epochs": 3}])
def test_invalid_pause(tmp_path, kwargs):
    with pytest.raises(ValueError, match="pause"):
        train(small_config(), tmp_path / "invalid", **kwargs)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires physical Apple MPS")
@pytest.mark.parametrize("mode", ["none", "diagonal", "structured"])
def test_mps_training_checkpoint_is_portable(tmp_path, mode):
    rng = torch.mps.get_rng_state().clone()
    config = small_config(device="mps", uncertainty=mode, epochs=1, train_samples=1)
    gpu = train(config, tmp_path / "gpu")
    assert torch.equal(rng, torch.mps.get_rng_state())
    state = torch.load(tmp_path / "gpu/model.pt", weights_only=True)
    assert all(t.device.type == "cpu" for t in state["state_dict"].values())
    cpu = evaluate(tmp_path / "gpu/model.pt", tmp_path / "cpu.json")
    assert (
        abs(
            cpu["evaluation"][0]["restored"]["psnr_db"]
            - gpu["evaluation"][0]["restored"]["psnr_db"]
        )
        <= 0.01
    )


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
        {"algorithm": "unknown"},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        small_config(**kwargs)
