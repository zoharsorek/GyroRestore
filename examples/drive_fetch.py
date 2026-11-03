#!/usr/bin/env python3
"""VM side: copy a finished run's Drive mirror (launch.py's drive_out: out/ + listing.txt) to a
staging folder outside /content/out, checkpoints excluded, each file checked against the mirror's
listing (auditor, 3 Nov: the arm A pull missed its eval when the VM released). Prints
NO_LISTING (the mirror never completed: unusable for readings), CKPT <name> <sha> for each
excluded checkpoint (to match against the SSD copy), FILE lines for the staged files (vm_sync's
listing format), then FETCH_OK or FETCH_BAD.

    python drive_fetch.py DRIVE_OUT STAGE
"""

import hashlib
import shutil
import sys
from pathlib import Path


def main(src: str, stage: str) -> int:
    src_p, stage_p = Path(src), Path(stage)
    if not (src_p / "listing.txt").is_file():
        print("NO_LISTING")
        return 1
    bad = 0
    for line in (src_p / "listing.txt").read_text().splitlines():
        _, name, sha = line.split()
        if name.endswith(".ckpt"):
            print("CKPT", name, sha)
            continue
        dst = stage_p / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (src_p / "out" / name).is_file():
            print("MISSING", name)
            bad += 1
            continue
        shutil.copyfile(src_p / "out" / name, dst)
        with open(dst, "rb") as f:
            ok = hashlib.file_digest(f, "sha256").hexdigest() == sha
        print("FILE", name, sha) if ok else print("SHA_BAD", name)
        bad += not ok
    for log in ("job.log",):  # mirrored beside out/, not listed
        if (src_p / "logs" / log).is_file():
            shutil.copyfile(src_p / "logs" / log, stage_p / log)
            print("LOG", log)
    print("FETCH_OK" if not bad else f"FETCH_BAD {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
