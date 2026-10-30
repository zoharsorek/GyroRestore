"""019 §32 Phase B orchestrator: commands, pinned gate scripts, the head-to-head."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s32_run  # noqa: E402
from s31_run import Stop  # noqa: E402


def args(tmp: Path, *extra: str):  # noqa: ANN201
    base = ["--data", str(tmp / "d"), "--v1-root", str(tmp / "v"), "--out", str(tmp / "o")]
    return s32_run.parse([*base, "--device", "cpu", *extra])


def test_train_cmd_runs_the_lightning_runner_with_overrides(tmp_path: Path):
    cmd = s32_run.train_cmd("joint", tmp_path / "r", ["paths.tables=/x"], ckpt=tmp_path / "m",
                            device="cuda")  # fmt: skip
    assert cmd[cmd.index("-c") + 1] == "gyrorestore.training.configs.s32.joint"
    assert cmd[cmd.index("--ckpt") + 1] == str(tmp_path / "m")
    assert cmd[-2:] == ["--override", "paths.tables=/x"] and "gyrorestore.training.run" in cmd


def test_overrides_point_every_stage_at_the_run_data(tmp_path: Path):
    run = s32_run.Run32(args(tmp_path, "--smoke"))
    out = run.overrides(["x=1"])
    assert f"paths.tables={tmp_path / 'd'}" in out and "x=1" in out and s32_run.SMOKE[0] in out


def test_changed_gate_script_stops_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def check(script: str) -> dict:
        if script.endswith("s30_predictor.py"):
            raise RuntimeError(f"{script}: closure differs from its audited pins")
        return {}

    monkeypatch.setattr(s32_run.audited, "check_pins", check)
    with pytest.raises(Stop, match="s30_predictor"):
        s32_run.Run32(args(tmp_path))


def test_head_to_head_uses_each_arms_chain_output(tmp_path: Path):
    run = s32_run.Run32(args(tmp_path))
    for ev, base, refined in (("eval", 20.0, True), ("eval_joint", 20.5, False)):
        for ds in ("s50", "v1"):
            d = run.out / ev / ds
            d.mkdir(parents=True)
            rows = []
            for f in range(6):
                rows.append({"frame": str(f), "arm": "predictor", "psnr_db": base + 0.01 * f})
                if refined:  # the decoupled arm adopted its refiner: "full" is its chain output
                    rows.append({"frame": str(f), "arm": "full", "psnr_db": base + 0.01 * f})
            (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rec = run.h2h()
    assert rec["joint_beats_decoupled"] is True
    assert rec["deltas"]["s50"]["mean_db"] == pytest.approx(0.5)


def test_every_output_gets_one_sidecar(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text("{}")
    (tmp_path / "a" / "._x.json").write_text("")
    assert s32_run.sidecars(tmp_path) == 1 and s32_run.sidecars(tmp_path) == 0
    assert (tmp_path / "a" / "x.json.sha256").read_text().split()[0] == s32_run.sha(
        tmp_path / "a" / "x.json"
    )


def test_cuda_needs_every_training_cap_and_the_joint_step_follows_its_cap(tmp_path: Path):
    with pytest.raises(Stop, match="cost-caps missing"):
        s32_run.Run32(args(tmp_path, "--device", "cuda", "--cost-caps", "recipe=3"))
    caps = ["recipe=3", "predictor=4", "refiner=8", "joint=40"]
    run = s32_run.Run32(args(tmp_path, "--device", "cuda", "--cost-caps", *caps,
                             "--gyro", str(tmp_path / "g")))  # fmt: skip
    out = run.overrides([], "joint")
    assert f"paths.gyro={tmp_path / 'g'}" in out
    assert "training.cost_cap={'units': 40.0, 'units_per_hour': 1.7}" in out
    hours = s32_run.s31_run.CAP * s32_run.s31_run.EST_H["joint"]
    assert hours == pytest.approx(40 / 1.7 + s32_run.EVAL_H)  # wall clock = the cap + its eval
    with pytest.raises(Stop, match="joint_frozen"):
        s32_run.Run32(args(tmp_path, "--device", "cuda", "--control", "--cost-caps", *caps))


def test_joint_stage_trains_full_joint_and_evaluates_its_own_recipe(tmp_path: Path, monkeypatch):
    run = s32_run.Run32(args(tmp_path, "--smoke"))
    seen = []
    monkeypatch.setattr(run, "run", lambda step, cmds: seen.append((step, cmds)))
    monkeypatch.setattr(run, "read", lambda step: {"run": str(tmp_path / step), "recipe": "R"})
    monkeypatch.setattr(s32_run, "write_merged", lambda best, out: out)
    monkeypatch.setattr(s32_run, "export_best", lambda d, m: tmp_path / "export")
    monkeypatch.setattr(s32_run.json, "loads", lambda text: {"best_path": "b"})
    monkeypatch.setattr(Path, "read_text", lambda self: "{}")
    monkeypatch.setattr(run, "decide", lambda step, rec, files=(): rec)
    for frozen in (False, True):
        run.joint(frozen=frozen)
    (s1, train), (_, evals), (s2, train2), _ = seen
    assert (s1, s2) == ("joint", "joint_frozen")
    cfg = train[0][train[0].index("-c") + 1]
    assert cfg.endswith("s32.full_joint")
    recipe = evals[0][evals[0].index("--recipe") + 1]
    assert str(recipe) == str(tmp_path / "export" / "recipe.pt")  # the joint run's own RecipeNet
    assert any("freeze_modules" in o and "recipe" in o for o in train2[0])


def test_index_overrides_target_the_anchor_calibration():
    """s32_run overrides callbacks.0 (smoke batches, control terms): index 0 must stay
    AuxWeightCalibration in the stages it touches."""
    from gyrorestore.training.configs.s32 import full_joint, joint

    for stage in (joint, full_joint):
        assert stage.get_config().callbacks[0]["cls"].endswith(":AuxWeightCalibration")
