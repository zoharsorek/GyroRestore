#!/usr/bin/env python3
"""Verify a VM → SSD pull before the VM is stopped (019 §32: smoke 3 lost timing.json to one empty
listing). The VM side prints one "FILE <name> <sha256>" line per output; a pull verifies only when
the listing is non-empty and every listed file is on the SSD with that SHA and a standard
"<sha256>  <name>" sidecar. Names may be relative paths (run/checkpoints/last.ckpt); the sidecar
holds the basename, as shasum -c run from the file's directory expects.

    python examples/vm_sync.py verify LISTING OUT_DIR   → exit 0 (OK) or 1 (problems printed)
    python examples/vm_sync.py todo LISTING OUT_DIR     → the names still to download
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def parse(listing: str) -> dict[str, str]:
    """name → sha256 from "FILE <name> <sha256>" lines (other lines ignored)."""
    out = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "FILE" and len(parts[2]) == 64:
            out[parts[1]] = parts[2]
    return out


def problems(remote: dict[str, str], out: Path) -> list[str]:
    """Why the pull does not verify yet (empty = verified)."""
    if not remote:
        return ["empty VM listing"]
    found = []
    for name, sha in sorted(remote.items()):
        local = out / name
        if not local.is_file():
            found.append(f"missing {name}")
        elif hashlib.sha256(local.read_bytes()).hexdigest() != sha:
            found.append(f"sha mismatch {name}")
        elif sidecar(local) != f"{sha}  {local.name}":
            found.append(f"bad sidecar {name}")
    return found


FIRST = ("summary.json", "rows.jsonl", "gpu.txt", "nproc.txt", "commit.txt", "launch.json")


def rank(name: str) -> tuple[int, str]:
    """Pull order (auditor, 3 Nov: the arm A pull lost the eval summary behind ~400 PNGs when the
    VM released): results and logs, then run records, then checkpoints, then images and tars."""
    base = Path(name).name
    if base in FIRST or base.endswith(".log"):
        return 0, name
    if base.endswith((".json", ".csv", ".html", ".txt")):
        return 1, name
    return (2 if base.endswith(".ckpt") else 3), name


def sidecar(path: Path) -> str | None:
    side = path.with_name(path.name + ".sha256")
    return side.read_text().strip() if side.is_file() else None


def write_sidecar(path: Path) -> None:
    """The standard "<sha256>  <name>" line (readable by shasum -c)."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{sha}  {path.name}\n")


def main(argv: list[str]) -> int:
    cmd, listing, out = argv[0], Path(argv[1]).read_text(), Path(argv[2])
    remote = parse(listing)
    if cmd == "todo":
        for name in sorted(remote, key=rank):
            local = out / name
            ok = local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() == remote[name]
            if ok and sidecar(local) != f"{remote[name]}  {local.name}":
                write_sidecar(local)
            if not ok:
                print(name)
        return 0
    found = problems(remote, out)
    for p in found:
        print("PULL_PROBLEM", p)
    print("PULL_VERIFIED" if not found else "PULL_UNVERIFIED", len(remote))
    return 0 if not found else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
