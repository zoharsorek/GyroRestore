"""examples/vm_sync.py: a VM → SSD pull verifies only with every listed file present, matching
SHA-256 and a standard sidecar; an empty listing never verifies."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import vm_sync  # noqa: E402


def _listing(files: dict[str, bytes]) -> str:
    return "noise\n" + "".join(
        f"FILE {n} {hashlib.sha256(b).hexdigest()}\n" for n, b in files.items()
    )


def test_pull_verification(tmp_path: Path):
    files = {"timing.json": b"{}", "commit.txt": b"abc"}
    remote = vm_sync.parse(_listing(files))
    assert vm_sync.problems({}, tmp_path) == ["empty VM listing"]
    assert vm_sync.problems(remote, tmp_path) == ["missing commit.txt", "missing timing.json"]
    for n, b in files.items():
        (tmp_path / n).write_bytes(b)
    assert vm_sync.problems(remote, tmp_path) == [
        "bad sidecar commit.txt",
        "bad sidecar timing.json",
    ]
    for n in files:
        vm_sync.write_sidecar(tmp_path / n)
    assert vm_sync.problems(remote, tmp_path) == []
    (tmp_path / "timing.json").write_bytes(b"{truncated")
    assert vm_sync.problems(remote, tmp_path) == ["sha mismatch timing.json"]
    listing = tmp_path / "listing.txt"
    listing.write_text(_listing(files))
    assert vm_sync.main(["verify", str(listing), str(tmp_path)]) == 1


def test_nested_names_verify_with_basename_sidecars(tmp_path: Path):
    files = {"e2e/checkpoints/gate.ckpt": b"ckpt"}
    remote = vm_sync.parse(_listing(files))
    (tmp_path / "e2e/checkpoints").mkdir(parents=True)
    (tmp_path / "e2e/checkpoints/gate.ckpt").write_bytes(b"ckpt")
    vm_sync.write_sidecar(tmp_path / "e2e/checkpoints/gate.ckpt")
    assert vm_sync.problems(remote, tmp_path) == []


def test_pull_order_puts_the_reading_first():
    """Auditor (3 Nov): results and logs, then run records, then checkpoints, then tars/images."""
    names = ["arm_a/val_images.tar", "arm_a/checkpoints/last.ckpt", "eval_a/panels.tar",
             "arm_a/gate.json", "eval_a/rows.jsonl", "arm_a.log",
             "eval_a/summary.json"]  # fmt: skip
    got = sorted(names, key=vm_sync.rank)
    assert got[:3] == ["arm_a.log", "eval_a/rows.jsonl", "eval_a/summary.json"]
    assert got[3:] == ["arm_a/gate.json", "arm_a/checkpoints/last.ckpt", "arm_a/val_images.tar",
                       "eval_a/panels.tar"]  # fmt: skip
