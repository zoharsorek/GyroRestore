import csv
import json

import pytest

from gyrorestore.cli import main


def test_cli_train_and_replay(tmp_path, capsys):
    run = tmp_path / "run"
    assert (
        main(
            [
                "demo",
                "--output",
                str(run),
                "--epochs",
                "1",
                "--train-samples",
                "1",
                "--eval-samples",
                "1",
                "--size",
                "12",
                "--width",
                "4",
                "--stages",
                "1",
                "--cg-steps",
                "2",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    assert main(["evaluate", str(run / "model.pt"), "--output", str(tmp_path / "replay.json")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"


@pytest.mark.parametrize("count", [1, 2])
def test_cli_capture_inspection(tmp_path, capsys, count):
    imu = tmp_path / "imu.csv"
    camera = tmp_path / "camera.csv"
    with imu.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["system_time_ns"])
        for i in range(count):
            writer.writerow([100, "packet", f"[{i * 500},[1,2,3],[4,5,6]]"])
    camera.write_text("frame_number,hardware_timestamp_ns,exposure_duration_ns\n0,1000,190\n")
    assert main(["inspect", "--imu", str(imu), "--camera", str(camera)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frames"] == 1 and result["imu_samples"] == count
    assert result["host_nonpositive_intervals"] == count - 1
    assert result["sensor_tick_median_interval"] == (500 if count == 2 else None)
    assert "unverified" in result["synchronization"]


def test_cli_requires_valid_commands():
    with pytest.raises(SystemExit) as error:
        main([])
    assert error.value.code == 2


@pytest.mark.parametrize("calibrated", [False, True])
def test_cli_intake_and_restore(tmp_path, capsys, calibrated):
    from dataclasses import asdict

    from test_intake import calibration, capture

    root = tmp_path / "raw"
    capture(root)
    calibration_file = tmp_path / "calibration.json"
    calibration_file.write_text(json.dumps(asdict(calibration())))
    identity = tmp_path / "identity.json"
    identity.write_text(json.dumps({"split": "development"}))
    manifest = tmp_path / "manifest.json"
    args = ["intake", "--root", str(root), "--output", str(manifest)]
    if calibrated:
        args += ["--calibration", str(calibration_file), "--identity", str(identity)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["eligible"] == int(calibrated)
    if calibrated:
        assert (
            main(
                [
                    "restore",
                    "--root",
                    str(root),
                    "--manifest",
                    str(manifest),
                    "--frame-id",
                    "7",
                    "--output",
                    str(tmp_path / "restored"),
                    "--steps",
                    "2",
                    "--samples",
                    "4",
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["status"] == "complete"


def test_cli_independent_validation(tmp_path, capsys):
    output = tmp_path / "physics.json"
    assert main(["validate-physics", "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(output.read_text())


def test_cli_study_dispatch(tmp_path, capsys, monkeypatch):
    from gyrorestore import cli
    from gyrorestore.study import StudyConfig

    def run(config, output):
        assert config == StudyConfig() and output == str(tmp_path)
        return {"status": "complete", "scope": "fixture"}

    monkeypatch.setattr(cli, "run_study", run)
    assert main(["study", "--output", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "fixture"


def test_cli_published_dispatch(tmp_path, monkeypatch, capsys):
    from gyrorestore import cli

    monkeypatch.setattr(
        cli, "published_run", lambda *a, **k: {"status": "fixture", "resume": k["resume"]}
    )
    assert (
        main(
            [
                "gyrodeblur",
                "--resume",
                "--manifest",
                "manifest",
                "--checkpoint",
                "weights",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {"status": "fixture", "resume": True}


def test_prepare_dispatch(tmp_path, monkeypatch, capsys):
    from gyrorestore import cli

    monkeypatch.setattr(cli, "prepare", lambda *a, **k: {"samples": k["expected_count"]})
    assert (
        main(
            [
                "prepare-gyroblur",
                "--root",
                "data",
                "--output",
                str(tmp_path),
                "--expected-count",
                "1",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["samples"] == 1


def test_real_smoke_dispatch(tmp_path, monkeypatch, capsys):
    from gyrorestore import cli

    def smoke(*a, **k):
        assert k == {
            "frame_id": 1,
            "size": 256,
            "device": "mps",
            "method": "dpir",
            "parameters": None,
        }
        return {"scope": "uncalibrated real-data smoke"}

    monkeypatch.setattr(cli, "real_smoke", smoke)
    assert (
        main(
            [
                "smoke-real",
                "--root",
                "capture",
                "--checkpoint",
                "weights",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert "uncalibrated" in json.loads(capsys.readouterr().out)["scope"]


def test_penalty_training_dispatch(tmp_path, monkeypatch, capsys):
    from gyrorestore import cli

    def train(*a, **k):
        assert k["device"] == "mps"
        return {"status": "complete", "best_epoch": 1}

    monkeypatch.setattr(cli, "train_penalties", train)
    assert main(["learn-penalties", "--checkpoint", "bank", "--output", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["best_epoch"] == 1
