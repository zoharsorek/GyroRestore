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
