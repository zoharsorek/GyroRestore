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
    (tmp_path / "examples" / "helper.py").write_text("X = 1\n")
    gate.write_text("import helper\n" + GATE)
    monkeypatch.setattr(ev, "REPO", tmp_path)
    monkeypatch.setattr(ev, "PATHS_ROOT", tmp_path / "ssd")
    pins = tmp_path / "pins.json"
    monkeypatch.setattr(ev, "PINS", pins)
    pins.write_text(json.dumps({"closures": {"examples/gate.py": ev.closure("examples/gate.py")}}))
    monkeypatch.setattr(ev, "git", lambda *a: "" if a[0] == "status" else "abc")
    return tmp_path


def small_module() -> ChainLightningModule:
    cfg = config("predictor")
    cfg.model.recipe, cfg.model.predictor = {}, {}  # the gate loaders' default heads
    return ChainLightningModule(cfg)


def run_gate(repo: Path, mode: str, timeout: float = 30.0, extra: str = "") -> dict:
    m = small_module()
    m.config.paths = ConfigDict({"tables": str(repo / "ssd" / "t")})
    out = repo / "run" / "eval" / mode
    args = ["--mode", mode, "--record", "{out}/r.json", "--data", "{paths.tables}" + extra]
    gate = ev.ScriptEvaluator("examples/gate.py", args, "{out}/r.json", timeout, "verdict")
    return gate(m, m.config, out)


def test_pass_flag_read_verbatim_with_provenance(fake_repo: Path):
    res = run_gate(fake_repo, "pass")
    assert res["pass"] is True and res["record"]["n"] == 1 and res["script_sha256"]
    tables = str(fake_repo / "ssd" / "t")
    assert res["git_commit"] == "abc" and "--data" in res["command"] and tables in res["command"]
    assert res["paths"] == {"paths.tables": tables}
    assert set(res["closure"]) == {"examples/gate.py", "examples/helper.py"}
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
    with pytest.raises(ValueError, match="not an audited"):
        ev.ScriptEvaluator("examples/other.py", [], "x", 1.0, "pass")


def test_a_changed_or_new_dependency_fails_closed(fake_repo: Path):
    gate = fake_repo / "examples" / "gate.py"
    original = gate.read_text()
    gate.write_text(original + "\n# edited\n")  # the entry script itself
    with pytest.raises(RuntimeError, match="gate.py"):
        run_gate(fake_repo, "pass")
    gate.write_text(original)
    helper = fake_repo / "examples" / "helper.py"
    helper.write_text("X = 2\n")  # a modified dependency, the entry script untouched
    with pytest.raises(RuntimeError, match="helper.py"):
        run_gate(fake_repo, "pass")
    helper.write_text("X = 1\n")
    (fake_repo / "examples" / "extra.py").write_text("Y = 1\n")
    (fake_repo / "examples" / "helper.py").write_text("import extra\nX = 1\n")
    with pytest.raises(RuntimeError, match="extra.py"):  # a new file in the closure
        run_gate(fake_repo, "pass")


def test_paths_outside_the_ssd_root_are_refused(fake_repo: Path):
    with pytest.raises(ValueError, match="outside"):
        ev.check_paths({"tables": "/tmp/elsewhere"})
    with pytest.raises(ValueError, match="outside"):
        ev.check_paths({"tables": str(fake_repo / "ssd" / ".." / "x")})


def test_committed_pins_match_the_tree():
    pins = json.loads(ev.PINS.read_text())["closures"]
    assert set(pins) == {"examples/s31_recipe.py", "examples/s30_predictor.py",
                         "examples/r27_refiner.py", "examples/s31_eval.py"}  # fmt: skip
    for script in pins:
        assert ev.check_pins(script) == pins[script]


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


def test_export_carries_a_recipe_conditioned_predictor(tmp_path: Path):
    """019 §32 fully joint: config.model.predictor {"recipe_dim": 10} exports, and the gate loaders
    rebuild it from the state (ParamPredictor.from_state)."""
    from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule

    cfg = config("full_joint")
    cfg.model.predictor = {"recipe_dim": 10}  # default widths, as the gate loaders build it
    m = ChainLightningModule(cfg)
    model_cfg = {**cfg.model.to_dict(), "recipe": {}, "predictor": {"recipe_dim": 10}}
    files = export_heads(m.state_dict(), model_cfg, tmp_path)
    loaded = ParamPredictor.from_state(torch.load(files["predictor"], weights_only=True))
    assert loaded.recipe is not None and loaded.recipe.in_features == 10
