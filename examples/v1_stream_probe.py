#!/usr/bin/env python3
"""019 §9E: stream the RecipeNet mini-probe's training videos from V1 train (other days).

PROTOCOL (019 §9E with the auditor's must-fix, committed before the run):

  Source    rimchang/GyroDVD revision 874aec86..., GyroVD_Syn_train.tar.gz.part-000..002
            read in order as ONE gzip tar stream (the train archive only).
  Keep      the first KEEP complete videos in archive order whose day is not 0427 and that are
            (a) listed in datalist/GyroVD_Syn_train.txt (V1 train, never val/test/chal) and
            (b) not in the 43-video subset (reports/v1-train-subset.json) nor among the videos
            of the 100 like-for-like frames (reports/v1-like-for-like-set.json).
            Every other member is skipped without extraction; a video cut off by the stop is
            deleted and not listed.
  Record    reports/v1-probe-train.json: bytes read, kept IDs and days, the membership checks,
            and the SHA-256 of every extracted file. Committed before training reads them.

    python examples/v1_stream_probe.py --dest DIR --datalist TRAIN_TXT [--keep 3]
"""

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from v1_train_subset import REPO, REVISION, Counting, video_of

PARTS = [f"GyroVD_Syn_train.tar.gz.part-{k:03d}" for k in range(3)]
SKIP_DAY = "0427"


class Concat:
    """The archive parts as one readable byte stream, opened lazily in order."""

    def __init__(self, urls):
        self.urls, self.current = list(urls), None

    def read(self, size=-1):
        while True:
            if self.current is None:
                if not self.urls:
                    return b""
                self.current = urllib.request.urlopen(self.urls.pop(0))
            data = self.current.read(size)
            if data:
                return data
            self.current = None


def excluded():
    sub = json.loads(Path("reports/v1-train-subset.json").read_text())["videos"]
    lfl = json.loads(Path("reports/v1-like-for-like-set.json").read_text())["videos"]
    return {v["id"] for v in sub} | {v["id"] if isinstance(v, dict) else v for v in lfl}


def eligible(key, train, skip):
    day, vid = key
    return day != SKIP_DAY and vid in train and vid not in skip


def demo():
    train, skip = {"0413/A", "0427/B", "0415/C"}, {"0415/C"}
    assert eligible(("0413", "0413/A"), train, skip)
    assert not eligible(("0427", "0427/B"), train, skip)  # the skipped day
    assert not eligible(("0415", "0415/C"), train, skip)  # excluded list
    assert not eligible(("0413", "0413/Z"), train, skip)  # not in the train datalist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--datalist", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("reports/v1-probe-train.json"))
    args = parser.parse_args()
    demo()
    train, skip = set(args.datalist.read_text().split()), excluded()
    args.dest.mkdir(parents=True, exist_ok=False)
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
    stream = Counting(Concat(base + p for p in PARTS))
    kept, hashes, current, seen = [], {}, None, []
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            key = video_of(member.name)
            if key is None:
                continue
            if key != current:
                if current is not None and eligible(current, train, skip):
                    kept.append(current)
                    print(len(kept), current[1], f"{stream.read_bytes / 1e9:.2f} GB", flush=True)
                    if len(kept) >= args.keep:
                        current = key
                        break
                current = key
                seen.append(key[0])
            if eligible(key, train, skip):
                archive.extract(member, args.dest, filter="data")
                if member.isfile():
                    data = (args.dest / member.name).read_bytes()
                    hashes[member.name] = hashlib.sha256(data).hexdigest()
    partial = args.dest / "GyroVD_Syn_train" / current[1]
    if current not in kept and partial.exists():
        shutil.rmtree(partial)
        hashes = {k: v for k, v in hashes.items() if video_of(k) != current}
    report = {
        "source": {"repo": REPO, "revision": REVISION, "files": PARTS},
        "compressed_bytes_read": stream.read_bytes,
        "videos": [{"day": d, "id": v} for d, v in kept],
        "checks": {
            "all_in_train_datalist": all(v in train for _, v in kept),
            "none_in_subset43_or_lfl100": not any(v in skip for _, v in kept),
            "none_on_day_0427": all(d != SKIP_DAY for d, _ in kept),
        },  # fmt: skip
        "days_passed": sorted(set(seen)),
        "file_sha256": hashes,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print("STREAM_DONE", len(kept), json.dumps(report["checks"]), flush=True)


if __name__ == "__main__":
    main()
