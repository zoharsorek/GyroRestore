#!/usr/bin/env python3
"""Stream the V1 (GyroVD-Syn) train subset reserved by Protocol 015 section 4a.

PROTOCOL (015 section 4a, frozen at tag freeze-015), fixed before the first run:

  Source    rimchang/GyroDVD revision 874aec86a97efea6bfc4346af80ff799b1f23dbf,
            GyroVD_Syn_train.tar.gz.part-000, read from byte 0 as one gzip tar stream.
  Stop      after the first 20 COMPLETE videos in archive order. If they cover fewer than 3
            capture days, continue until 3 days are covered or 20 GB (20e9 bytes) of the
            compressed stream have been read, whichever comes first. A video is complete when
            the stream moves on to another video's members; a video cut off by the stop is
            deleted and not listed.
  Record    the compressed byte count read, every kept video's ID and day, and the SHA-256 of
            every extracted file; the kept IDs are excluded from any future training set
            (002 Amendment 2 part 6b). The report is committed before anything reads the
            videos.
  Safety    extraction uses tarfile's "data" filter into a fresh directory outside Git.
  If the cap is hit with fewer than 3 days, the reading is recorded in a dated 015 amendment
  before the identifiability analysis runs (auditor note on 015).

    uv run --frozen python examples/v1_train_subset.py \\
        --dest "/Volumes/PortableSSD/Zohar Research/benchmarks/GyroVD/syn_train_subset"
"""

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_url

REPO, REVISION = "rimchang/GyroDVD", "874aec86a97efea6bfc4346af80ff799b1f23dbf"
PART = "GyroVD_Syn_train.tar.gz.part-000"
VIDEOS, DAYS, CAP = 20, 3, 20e9


class Counting:
    """File-like wrapper counting compressed bytes read."""

    def __init__(self, raw):
        self.raw, self.read_bytes = raw, 0

    def read(self, size=-1):
        data = self.raw.read(size)
        self.read_bytes += len(data)
        return data


def video_of(name):
    """('0413', '0413/VID_x') for 'GyroVD_Syn_train/0413/VID_x/...', else None."""
    parts = Path(name.removeprefix("./")).parts
    return (parts[1], "/".join(parts[1:3])) if len(parts) >= 4 else None


def done(videos):
    days = {day for day, _ in videos}
    return len(videos) >= VIDEOS and len(days) >= DAYS


def demo():
    assert video_of("GyroVD_Syn_train/0413/VID_1/blur/a.png") == ("0413", "0413/VID_1")
    assert video_of("./GyroVD_Syn_train/0413/VID_1/gt/a.png") == ("0413", "0413/VID_1")
    assert video_of("GyroVD_Syn_train/0413/VID_1") is None
    assert not done([("0413", str(i)) for i in range(25)])
    assert done([(d, str(i)) for i, d in enumerate(["0413", "0415", "0419"] * 7)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/v1-train-subset.json"))
    args = parser.parse_args()
    demo()
    args.dest.mkdir(parents=True, exist_ok=False)
    url = hf_hub_url(REPO, PART, repo_type="dataset", revision=REVISION)
    stream = Counting(urllib.request.urlopen(url))
    kept, hashes, current, stop = [], {}, None, None
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            key = video_of(member.name)
            if key is None:
                continue
            if current is not None and key != current:
                kept.append(current)
                print(len(kept), current[1], f"{stream.read_bytes / 1e9:.2f} GB", flush=True)
                if len(kept) >= VIDEOS and (done(kept) or stream.read_bytes >= CAP):
                    stop = "rule satisfied" if done(kept) else "20 GB cap"
                    current = key
                    break
            current = key
            archive.extract(member, args.dest, filter="data")
            if member.isfile():
                path = args.dest / member.name
                hashes[member.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if stop is None:
        stop = "end of part-000"
    partial = args.dest / "GyroVD_Syn_train" / current[1] if current not in kept else None
    if partial is not None and partial.exists():
        shutil.rmtree(partial)  # cut off by the stop: not complete, not listed
        hashes = {k: v for k, v in hashes.items() if video_of(k) != current}
    report = {
        "source": {"repo": REPO, "revision": REVISION, "file": PART},
        "compressed_bytes_read": stream.read_bytes,
        "stop": stop,
        "videos": [{"day": day, "id": vid} for day, vid in kept],
        "days": sorted({day for day, _ in kept}),
        "excluded_from_training": [vid for _, vid in kept],
        "file_sha256": hashes,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(stop, len(kept), "videos,", len(report["days"]), "days")


if __name__ == "__main__":
    main()
