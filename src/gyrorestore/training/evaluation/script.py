"""ScriptEvaluator: an audited gate script run unchanged on the selected checkpoint, fail-closed."""

from __future__ import annotations

import hashlib
import json
import string
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from gyrorestore.training.evaluation.export import export_heads

REPO = Path(__file__).resolve().parents[4]
PINS = Path(__file__).with_name("pins.json")  # examples/s32_pin_gates.py, audit-noted commits only
PATHS_ROOT = Path("/Volumes/PortableSSD/Zohar Research")  # {paths.*} must resolve under it
SCOPES = ("examples", "src/gyrorestore")  # the repository files a gate's closure may contain


def sha256(path: Path) -> str:
    """SHA-256 of a file.

    path: the file.
    Returns: hex digest.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args: str) -> str:
    """A git command's stdout in the repository.

    args: git arguments.
    Returns: stripped stdout.
    """
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO,
                          check=True).stdout.strip()  # fmt: skip


def closure(script: str) -> dict[str, str]:
    """Repository files a gate script imports, transitively (modulefinder), with their SHA-256.

    script: repository-relative entry script.
    Returns: {relative path: sha256}, the entry script included.
    """
    from modulefinder import ModuleFinder

    # repository roots only: third-party and stdlib imports stay unresolved, never scanned
    finder = ModuleFinder(path=[str(REPO / scope.split("/")[0]) for scope in SCOPES])
    finder.run_script(str(REPO / script))
    files = {Path(m.__file__).resolve() for m in finder.modules.values() if m.__file__}
    roots = [(REPO / scope).resolve() for scope in SCOPES]
    keep = sorted(f for f in files if any(f.is_relative_to(r) for r in roots))
    return {str(f.relative_to(REPO.resolve())): sha256(f) for f in keep}


def check_pins(script: str) -> dict[str, str]:
    """Fail closed unless the script's closure equals its pinned {path: sha} exactly.

    script: repository-relative entry script.
    Returns: the pinned closure.
    """
    pins = json.loads(PINS.read_text())["closures"]
    if script not in pins:
        raise ValueError(f"{script} is not a pinned gate script")
    now, pinned = closure(script), pins[script]
    bad = sorted(k for k in set(now) | set(pinned) if now.get(k) != pinned.get(k))
    if bad:
        raise RuntimeError(f"{script}: closure differs from its audited pins: {bad}")
    return pinned


def check_paths(paths: Mapping[str, Any]) -> dict[str, str]:
    """config.paths values, each required to resolve under PATHS_ROOT.

    paths: config.paths.
    Returns: {"paths.<name>": value} verbatim.
    """
    root = PATHS_ROOT.resolve()
    for name, value in paths.items():
        if not Path(str(value)).resolve().is_relative_to(root):
            raise ValueError(f"paths.{name} = {value!r} is outside {PATHS_ROOT}")
    return {f"paths.{k}": str(v) for k, v in paths.items()}


def fill(template: str, values: Mapping[str, str]) -> str:
    """Substitute {ckpt}/{out}/{device} and {paths.<name>}; any other field is an error.

    template: one argument.
    values: placeholder values (paths.<name> keys included).
    Returns: the argument.
    """
    fields = [f for _, f, _, _ in string.Formatter().parse(template) if f is not None]
    for field in fields:
        if field not in values:
            raise ValueError(f"placeholder {{{field}}} in {template!r} is not allowed")
    for field in fields:
        template = template.replace(f"{{{field}}}", values[field])
    return template


class ScriptEvaluator:
    """Runs `python <script> <args>` on the module's exported heads and returns the gate record.

    The gate's own pass flag is read verbatim; a non-zero exit, a timeout, a missing record or a
    missing pass flag raises (the run stops).
    """

    def __init__(self, script: str, args: Sequence[str], record: str, timeout_s: float,
                 pass_key: str, device_first: bool = False) -> None:  # fmt: skip
        """script: repository-relative path pinned in pins.json; args: arguments with placeholders;
        record: the JSON the script writes (with placeholders); timeout_s: wall-clock limit
        (1.5× the gate's estimate); pass_key: the record's pass flag; device_first: the script
        takes --device before its subcommand (r27_refiner)."""
        if script not in json.loads(PINS.read_text())["closures"]:
            raise ValueError(f"{script} is not an audited gate script")
        self.script, self.args, self.record = script, list(args), record
        self.timeout_s, self.pass_key, self.device_first = timeout_s, pass_key, device_first

    def __call__(self, module: Any, config: Any, out: Path) -> dict[str, Any]:
        """Export the heads, run the gate, return its record with provenance.

        module: the selected (best) LightningModule.
        config: the experiment config (paths.* placeholders).
        out: this evaluator's directory (experiment_dir/eval/<name>).
        Returns: {"pass", "record", "script", "script_sha256", "git_commit", "selection", ...}.
        """
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        script = REPO / self.script
        pinned = check_pins(self.script)
        digest = pinned[self.script]
        selection_file = out.parent.parent / "selection.json"
        selection = json.loads(selection_file.read_text()) if selection_file.exists() else None
        step = selection["best_step"] if selection else None
        export_heads(module.state_dict(), config.model, out / "export", steps=step)
        device = module.device.type
        paths = check_paths(config.get("paths", {}))
        values = {"ckpt": str(out / "export"), "out": str(out), "device": device, **paths}
        args = [fill(a, values) for a in self.args]
        command = [sys.executable, str(script)]
        command += ["--device", device, *args] if self.device_first else args
        try:
            done = subprocess.run(command, capture_output=True, text=True, cwd=REPO,
                                  timeout=self.timeout_s)  # fmt: skip
        except subprocess.TimeoutExpired as e:
            (out / "stdout.txt").write_text(str(e.stdout or ""))
            (out / "stderr.txt").write_text(str(e.stderr or ""))
            raise RuntimeError(f"{self.script} timed out after {self.timeout_s} s") from e
        (out / "stdout.txt").write_text(done.stdout)
        (out / "stderr.txt").write_text(done.stderr)
        if done.returncode:
            raise RuntimeError(f"{self.script} exited {done.returncode}: {done.stderr[-2000:]}")
        record_path = Path(fill(self.record, values))
        if not record_path.exists():
            raise RuntimeError(f"{self.script} wrote no record at {record_path}")
        record = json.loads(record_path.read_text())
        if self.pass_key not in record or not isinstance(record[self.pass_key], bool):
            raise RuntimeError(f"{record_path} has no boolean {self.pass_key!r}")
        return {"pass": record[self.pass_key], "record": record, "script": self.script,
                "script_sha256": digest, "git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain")), "selection": selection,
                "command": command, "paths": paths, "closure": pinned}  # fmt: skip
