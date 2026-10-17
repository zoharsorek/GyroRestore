#!/usr/bin/env python3
"""019 §10c: the S dev pack for the S-fair eval (the 150 cases A7 was scored on).

Holds exactly what s_fair_eval reads for those cases: train/{sharp,avg_blur,sat_mask}/<id>.png,
gyro_train.txt and the train starting-point file. The 14 B6-paired cases are inside the 150.
`manifest` writes reports/dev150-pack.json (per-file SHA-256) from a full tree; `build` copies the
listed files from a tree (the SSD locally, or the extracted gbs_train.tar on a CPU VM), checks
every SHA against the committed manifest and writes a tar; `check` verifies an extracted pack.

    python examples/dev150_pack.py manifest --root data/GyroBlur-Synth
    python examples/dev150_pack.py build --root TREE --out PACK.tar
    python examples/dev150_pack.py check --root EXTRACTED/GyroBlur-Synth
"""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

MANIFEST = Path("reports/dev150-pack.json")


def members():
    ids = json.loads(Path("reports/u018-subset150.json").read_text())["ids"]
    files = ["gyro_train.txt", "train/GyroBlur-Synth_train_starting_point.txt"]
    return files + [
        f"train/{d}/{c:06d}.png" for c in ids for d in ("sharp", "avg_blur", "sat_mask")
    ]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(root):
    MANIFEST.write_text(json.dumps({m: sha(root / m) for m in members()}, indent=0) + "\n")
    print("MANIFEST", len(members()))


def check(root):
    want = json.loads(MANIFEST.read_text())
    bad = [m for m, s in want.items() if not (root / m).exists() or sha(root / m) != s]
    print("PACK_CHECK", "OK" if not bad else f"BAD {len(bad)} {bad[:5]}", flush=True)
    return not bad


def build(root, out):
    if not check(root):
        raise SystemExit(1)
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        for m in sorted(json.loads(MANIFEST.read_text())):
            tar.add(root / m, arcname=f"GyroBlur-Synth/{m}", recursive=False)
    print("PACK", out, Path(out).stat().st_size // 2**20, "MB", sha(out), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("manifest", "build", "check"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "manifest":
        manifest(args.root)
    elif args.mode == "build":
        build(args.root, args.out)
    elif not check(args.root):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
