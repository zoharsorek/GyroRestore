import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s31_run  # noqa: E402


class Fake:
    """Stands in for subprocess.run: writes each command's outputs; gate outcomes from `passes`."""

    def __init__(self, out, passes, fail_on=None, slow_on=None):
        self.out, self.passes, self.fail_on, self.slow_on = out, passes, fail_on, slow_on
        self.cmds, self.seen = [], []

    def arg(self, cmd, flag):
        return cmd[cmd.index(flag) + 1]

    def __call__(self, cmd, timeout):
        cmd = [str(c) for c in cmd]
        script, sub = Path(cmd[2]).name, cmd[3] if len(cmd) > 3 else ""
        self.cmds.append((script, cmd))
        self.seen.append(sorted(p.name for p in self.out.glob("decision_*.json")))
        if self.fail_on and self.fail_on in " ".join(cmd):
            return SimpleNamespace(returncode=2)
        if self.slow_on and self.slow_on in " ".join(cmd):
            raise subprocess.TimeoutExpired(cmd, timeout)
        if script == "r30_trust.py":
            Path(self.arg(cmd, "--record")).write_text(json.dumps(
                {"sigma_star_255": 70, "c": 0.35, "edges_unresolved": []}))  # fmt: skip
        elif "train" in cmd and "--out" in cmd and script != "s31_eval.py":
            out = Path(self.arg(cmd, "--out"))
            out.mkdir(parents=True, exist_ok=True)
            name = {"s31_recipe.py": "recipe.pt", "s30_predictor.py": "predictor.pt"}
            (out / name.get(script, "last.pt")).write_bytes(b"w")
        elif "--record" in cmd and script != "s31_eval.py":
            rec = Path(self.arg(cmd, "--record"))
            key = rec.stem
            if key == "gate1_a" and self.passes.get("empty_a"):
                return SimpleNamespace(returncode=0)
            if key == "gate_r":
                body = {"R_pass": self.passes["gate_r"]}
            elif key == "refiner_gate":  # r27_refiner gate's own key
                body = {"clean_no_harm_pass": self.passes.get("refiner_gate", True)}
            else:
                body = {"pass": self.passes.get(key.split("_")[0], True)}
            rec.write_text(json.dumps(body))
        elif script == "s31_eval.py" and sub == "gates":
            Path(self.arg(cmd, "--record")).write_text("{}")
        return SimpleNamespace(returncode=0)


def go(tmp_path, passes, extra=(), **kw):
    fake = Fake(tmp_path / "o", passes, **kw)
    argv = ["--data", str(tmp_path / "d"), "--v1-root", str(tmp_path / "v"), "--out",
            str(tmp_path / "o"), "--device", "cpu", *extra]  # fmt: skip
    return s31_run.main(argv, runner=fake), fake


def decision(tmp_path, step):
    return json.loads((tmp_path / "o" / f"decision_{step}.json").read_text())


def chain_args(fake, script, sub):
    return next(c for s, c in fake.cmds if s == script and sub in c)


def test_all_pass_adopts_every_block(tmp_path):
    code, fake = go(tmp_path, {"gate_r": True})
    assert code == 0
    recipe = decision(tmp_path, "recipe")["recipe"]
    assert recipe and decision(tmp_path, "predictor")["P_pass"]
    gate1 = chain_args(fake, "s30_predictor.py", "gate1")
    assert gate1[gate1.index("--recipe") + 1] == recipe  # gate 1 scored on H′
    ev = chain_args(fake, "s31_eval.py", "run")
    assert ev[ev.index("--recipe") + 1] == recipe and ev[ev.index("--refiner") + 1] != "none"


def test_recipe_fail_drops_recipenet_downstream(tmp_path):
    code, fake = go(tmp_path, {"gate_r": False})
    assert code == 0 and decision(tmp_path, "recipe")["recipe"] is None
    assert "--recipe" not in chain_args(fake, "s30_predictor.py", "gate1")
    samples = chain_args(fake, "s31_chain.py", "samples")
    assert samples[samples.index("--recipe") + 1] == "none"


def test_predictor_fail_falls_back_to_the_refit(tmp_path):
    code, fake = go(tmp_path, {"gate_r": True, "gate1c": False})
    p = decision(tmp_path, "predictor")
    assert code == 0 and not p["P_pass"] and p["predictor"] is None and p["fixed"] == [70, 0.35]
    ev = chain_args(fake, "s31_eval.py", "run")
    assert ev[ev.index("--predictor") + 1] == "none" and ev[ev.index("--fixed") + 1] == "70,0.35"


def test_empty_band_counts_as_a_recorded_fail(tmp_path):
    go(tmp_path, {"gate_r": True, "empty_a": True})
    p = decision(tmp_path, "predictor")
    assert not p["P_pass"] and p["gates"]["gate1_a"]["why"].startswith("no record")


def test_nonzero_exit_stops_the_run(tmp_path):
    code, fake = go(tmp_path, {"gate_r": True}, fail_on="gate1c")
    assert code == 1 and not (tmp_path / "o" / "decision_predictor.json").exists()
    assert not any(s == "s31_chain.py" for s, _ in fake.cmds)


def test_cap_stops_the_run(tmp_path):
    code, fake = go(tmp_path, {"gate_r": True}, slow_on="s31_chain.py")
    assert code == 1 and not (tmp_path / "o" / "decision_refiner.json").exists()
    assert not any(s == "s31_eval.py" for s, _ in fake.cmds)


def test_decisions_are_on_disk_before_the_next_step(tmp_path):
    _, fake = go(tmp_path, {"gate_r": True})
    first = {s: i for i, (s, c) in reversed(list(enumerate(fake.cmds)))}
    assert "decision_refit.json" in fake.seen[first["s31_recipe.py"]]
    assert "decision_recipe.json" in fake.seen[first["s30_predictor.py"]]
    assert "decision_predictor.json" in fake.seen[first["s31_chain.py"]]
    assert "decision_refiner.json" in fake.seen[first["s31_eval.py"]]


def test_force_fail_needs_smoke(tmp_path):
    with pytest.raises(SystemExit):
        go(tmp_path, {"gate_r": True}, extra=["--force-fail", "recipe"])
    code, _ = go(tmp_path, {"gate_r": True}, extra=["--smoke", "--force-fail", "recipe"])
    assert code == 0 and decision(tmp_path, "recipe")["why"] == "forced (smoke)"


def test_refiner_gate_fail_drops_the_refiner(tmp_path):
    code, fake = go(tmp_path, {"gate_r": True, "refiner_gate": False})
    assert code == 0 and decision(tmp_path, "refiner")["refiner"] is None
    ev = chain_args(fake, "s31_eval.py", "run")
    assert ev[ev.index("--refiner") + 1] == "none" and ev[ev.index("--root") + 1].endswith("v")
    samples = chain_args(fake, "s31_chain.py", "samples")
    assert samples.index("--device") < samples.index("samples") and "--frames" in samples
