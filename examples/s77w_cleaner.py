#!/usr/bin/env python3
"""019 §77w: observation cleaner y → H x (reports/s77w-cleaner-preregistration.md).

pack   the slim §77p pool for the VM: blur, H x and sat in fp16, support; manifest copied;
       files.sha256 in shasum -c format.

    python examples/s77w_cleaner.py pack --out DIR
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

POOL = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/pool")


def do_pack(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((POOL / "manifest.json").read_text())
    shutil.copy(POOL / "manifest.json", out / "manifest.json")
    lines = []
    for case in manifest["train"] + manifest["val"]:
        rec = torch.load(POOL / f"{case:06d}.pt", weights_only=True)
        slim = dict(blur=rec["blur"].half(), hx=rec["hx"].half(), sat=rec["sat"].half(),
                    support=rec["support"])  # fmt: skip
        name = f"{case:06d}.pt"
        torch.save(slim, out / name)
        lines.append(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}")
    for name in ("manifest.json",):
        lines.append(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}")
    (out / "files.sha256").write_text("\n".join(lines) + "\n")
    print("PACK_DONE", len(lines), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["pack"])
    a.add_argument("--out", required=True)
    args = a.parse_args()
    do_pack(args)


if __name__ == "__main__":
    main()
