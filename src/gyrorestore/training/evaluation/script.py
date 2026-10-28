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
# the audited gate scripts (auditor, 28 Oct: changes only in an audit-noted commit)
AUDITED = {
    "examples/s31_recipe.py": "4b64a365f9659c03b9e37af6fac8ca9dc8170ac2cc50d2387193a9526c049908",
    "examples/s30_predictor.py": "f31e8da882ec5c740819d388a80e52a4394e79d0b75c2cd8f876723aa41722ce",
    "examples/r27_refiner.py": "a92f24776fa3cf815a74045940736a838eac981f794c8640d7836d2f13e53179",
    "examples/s31_eval.py": "766d66ad59c6ce48323080d94416f4394d5cfa3f9df474e7ced630e037bad3df",
}  # at 55f6a3c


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
        """script: repository-relative path in AUDITED; args: arguments with placeholders;
        record: the JSON the script writes (with placeholders); timeout_s: wall-clock limit
        (1.5× the gate's estimate); pass_key: the record's pass flag; device_first: the script
        takes --device before its subcommand (r27_refiner)."""
        if script not in AUDITED:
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
        digest = sha256(script)
        if digest != AUDITED[self.script]:
            raise RuntimeError(f"{self.script} differs from its audited version ({digest})")
        selection_file = out.parent.parent / "selection.json"
        selection = json.loads(selection_file.read_text()) if selection_file.exists() else None
        step = selection["best_step"] if selection else None
        export_heads(module.state_dict(), config.model, out / "export", steps=step)
        device = module.device.type
        values = {"ckpt": str(out / "export"), "out": str(out), "device": device,
                  **{f"paths.{k}": str(v) for k, v in config.paths.items()}}  # fmt: skip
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
                "command": command}  # fmt: skip
