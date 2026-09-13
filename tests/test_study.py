"""Bounded development execution, provenance and operator-budget accounting."""

import json

import pytest
import torch

from gyrorestore.model import UnrolledRestorer
from gyrorestore.study import StudyConfig, run_study, timed_inference
from gyrorestore.synthetic import make_example


def test_bounded_study_complete_cases_and_configuration(tmp_path):
    config = StudyConfig(
        epochs=1,
        train_samples=1,
        eval_samples=1,
        size=12,
        widths=(4,),
        stages=(1,),
        cg_steps=2,
        baseline_steps=3,
    )
    report = run_study(config, tmp_path / "study")
    assert report["status"] == "complete"
    assert len(report["architecture"]) == 2 and len(report["controls"]) == 2
    assert {r["algorithm"] for r in report["architecture"]} == {"hqs", "pg"}
    assert len(report["baselines"]) == 12
    pilots = report["pilot_diagnostics"][0]["results"]
    assert len(pilots) == 8 and sum(r["oracle"] for r in pilots) == 2
    assert {r["gyro"] for r in report["gyro_diagnostics"][0]["results"]} == {
        "measured",
        "absent",
        "wrong_sign",
        "shuffled",
    }
    assert report["scope"] == "procedural development; no benchmark or confirmatory claim"
    assert json.loads((tmp_path / "study/config.json").read_text())["epochs"] == 1
    assert len(report["config_sha256"]) == 64
    assert (
        report["architecture"][0]["operator_calls"]["forward"]
        > report["architecture"][1]["operator_calls"]["forward"]
    )
    with pytest.raises(FileExistsError):
        run_study(config, tmp_path / "study")


def test_study_failure_is_recorded(tmp_path, monkeypatch):
    from gyrorestore import study

    def fail(*a, **k):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(study, "train", fail)
    with pytest.raises(RuntimeError):
        run_study(StudyConfig(), tmp_path / "failed")
    assert json.loads((tmp_path / "failed/report.json").read_text())["status"] == "failed"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_profile_mps_is_synchronized():
    sample = make_example(4, size=12)
    model = UnrolledRestorer(width=4, stages=1, cg_steps=2, initial_beta=10000).to("mps")
    result = timed_inference(model, sample, "none", "mps")
    assert result["median_ms"] > 0 and result["p95_ms"] >= result["median_ms"]
    assert result["operator_calls"]["forward"] > 0


def test_architecture_search_cap():
    with pytest.raises(ValueError, match="bounded"):
        StudyConfig(widths=(4, 8, 12))


def test_synchronization_dispatch_without_accelerator(monkeypatch):
    """Portable CI checks call ordering; physical parity is tested separately on MPS."""
    from gyrorestore import study

    calls = []
    monkeypatch.setattr(study, "move_problem", lambda y, op, noise, device: (y, op, noise))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("synchronize"))
    sample = make_example(4, size=12)
    model = UnrolledRestorer(width=4, stages=1, cg_steps=2, initial_beta=10000)
    timed_inference(model, sample, "none", "mps")
    assert calls == ["synchronize"] * 12
