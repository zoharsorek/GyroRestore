"""019 §32 evaluators: ScriptEvaluator fails closed; exports round-trip through the old loaders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from ml_collections import ConfigDict

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from test_training_chain_module import batch, config  # noqa: E402

from gyrorestore.predictor import ParamPredictor  # noqa: E402
from gyrorestore.recipe_head import RecipeHead  # noqa: E402
from gyrorestore.training.evaluation import script as ev  # noqa: E402
from gyrorestore.training.evaluation.export import export_heads  # noqa: E402
from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule  # noqa: E402

GATE = """
import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = args["--mode"]
if mode == "fail":
    sys.exit(3)
if mode == "slow":
    import time; time.sleep(5)
if mode != "norecord":
    rec = {"other": True} if mode == "nokey" else {"verdict": mode == "pass", "n": 1}
    open(args["--record"], "w").write(json.dumps(rec))
print("ran", mode)
"""


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "examples").mkdir()
    gate = tmp_path / "examples" / "gate.py"
    gate.write_text(GATE)
    monkeypatch.setattr(ev, "REPO", tmp_path)
    monkeypatch.setattr(ev, "AUDITED", {"examples/gate.py": ev.sha256(gate)})
    monkeypatch.setattr(ev, "git", lambda *a: "" if a[0] == "status" else "abc")
    return tmp_path


def small_module() -> ChainLightningModule:
    cfg = config("predictor")
    cfg.model.recipe, cfg.model.predictor = {}, {}  # the gate loaders' default heads
    return ChainLightningModule(cfg)


def run_gate(repo: Path, mode: str, timeout: float = 30.0, extra: str = "") -> dict:
    m = small_module()
    m.config.paths = ConfigDict({"tables": "/t"})
    out = repo / "run" / "eval" / mode
    args = ["--mode", mode, "--record", "{out}/r.json", "--data", "{paths.tables}" + extra]
    gate = ev.ScriptEvaluator("examples/gate.py", args, "{out}/r.json", timeout, "verdict")
    return gate(m, m.config, out)


def test_pass_flag_read_verbatim_with_provenance(fake_repo: Path):
    res = run_gate(fake_repo, "pass")
    assert res["pass"] is True and res["record"]["n"] == 1 and res["script_sha256"]
    assert res["git_commit"] == "abc" and "--data" in res["command"] and "/t" in res["command"]
    out = fake_repo / "run" / "eval" / "pass"
    assert (out / "stdout.txt").read_text().strip() == "ran pass"
    assert (out / "export" / "predictor.pt").exists()
    assert run_gate(fake_repo, "reject")["pass"] is False


@pytest.mark.parametrize("mode", ["fail", "norecord", "nokey"])
def test_failures_stop_the_run(fake_repo: Path, mode: str):
    with pytest.raises(RuntimeError):
        run_gate(fake_repo, mode)


def test_timeout_stops_the_run(fake_repo: Path):
    with pytest.raises(RuntimeError, match="timed out"):
        run_gate(fake_repo, "slow", timeout=1.0)


def test_changed_script_and_unknown_placeholders_are_refused(fake_repo: Path):
    with pytest.raises(ValueError, match="not allowed"):
        run_gate(fake_repo, "pass", extra="{paths.other}")
    (fake_repo / "examples" / "gate.py").write_text(GATE + "\n# edited\n")
    with pytest.raises(RuntimeError, match="audited"):
        run_gate(fake_repo, "pass")
    with pytest.raises(ValueError, match="not an audited"):
        ev.ScriptEvaluator("examples/other.py", [], "x", 1.0, "pass")


def test_allow_list_pins_the_committed_gate_scripts():
    for script, digest in ev.AUDITED.items():
        assert ev.sha256(ev.REPO / script) == digest, script


@pytest.mark.parametrize("mode", ["predictor", "joint"])
def test_exported_heads_round_trip_through_the_old_loaders(tmp_path: Path, mode: str):
    import r27_refiner as r27

    cfg = config(mode)
    cfg.model.recipe, cfg.model.predictor = {}, {}
    cfg.model.init_seed = 5
    m = ChainLightningModule(cfg).eval()
    files = export_heads(m.state_dict(), cfg.model, tmp_path, steps=7)
    b = batch()
    recipe = RecipeHead().eval()
    recipe.load_state_dict(torch.load(files["recipe"], weights_only=True))  # s30_predictor
    predictor = ParamPredictor().eval()
    predictor.load_state_dict(torch.load(files["predictor"], weights_only=True))
    record = torch.load(files["refiner"], weights_only=False)  # r27_refiner gate
    refiner = r27.Refiner1().eval()
    refiner.load_state_dict(record["state"])
    with torch.no_grad():
        assert torch.equal(recipe(b.inputs_h, b.sigma_n, b.gyro),
                           m.model.predict_recipe(b.inputs_h, b.sigma_n, b.gyro))  # fmt: skip
        for a, c in zip(predictor(b.inputs_h, b.sigma_n),
                        m.model.predict_params(b.inputs_h, b.sigma_n), strict=True):  # fmt: skip
            assert torch.equal(a, c)
        cached = {"s1": b.s1, "z1": b.z1, "r1": b.r1, "light": b.light, "valid": b.valid}
        assert torch.equal(refiner(cached), m.model.refine(b.s1, b.z1, b.r1, b.light, b.valid))
    assert record["arm"] == "refiner" and record["steps"] == 7
    assert record["arch"] == r27.ARCH1


def test_export_refuses_non_default_gate_heads(tmp_path: Path):
    cfg = config("predictor")  # TINY widths: the gate scripts could not load them
    with pytest.raises(ValueError, match="defaults"):
        export_heads(ChainLightningModule(cfg).state_dict(), cfg.model, tmp_path)


def test_records_are_json(fake_repo: Path):
    json.dumps(run_gate(fake_repo, "pass"), default=str)
