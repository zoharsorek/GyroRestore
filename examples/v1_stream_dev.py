#!/usr/bin/env python3
"""019 §9F: re-stream the V1 dev frames (the PortableSSD subset) from the public archive.

PROTOCOL (019 §9F, user go 15 Oct; the splits are frozen at 4d57374):

  Source    rimchang/GyroDVD revision 874aec86..., GyroVD_Syn_train.tar.gz.part-000, the same
            part the local 43-video subset came from (reports/v1-train-subset.json).
  Keep      rank videos (8): meta_info plus every file of the 40 rank frames (rank_frames());
            eval videos (15): every file. Nothing else is extracted. Splits are read from
            reports/v1-dev-splits.json.
  Verify    every kept file's SHA-256 must equal the subset's recorded SHA-256, every expected
            file must arrive, and the stream stops once all 23 videos have passed.
  Record    reports/v1-dev-pack.json: bytes read, file counts, and the checks.

    python examples/v1_stream_dev.py --dest DIR
"""

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

from v1_train_subset import PART, REPO, REVISION, Counting, video_of

SPLITS = Path(
    "reports/v1-dev-splits.json"
)  # written from recipe_ablation; test_recipe_ablation checks it


def wanted(name, rank, eval_videos):
    """Keep this archive member? rank: {video: set of frame indices}."""
    key = video_of(name)
    if key is None:
        return False
    video = key[1]
    if video in eval_videos:
        return True
    if video not in rank:
        return False
    parts = Path(name.removeprefix("./")).parts
    if parts[3] == "meta_info":
        return True
    match = re.match(r"(\d{6})_", parts[-1])
    return match is not None and int(match[1]) in rank[video]


def expected(recorded, rank, eval_videos):
    return {k: v for k, v in recorded.items() if wanted(k, rank, eval_videos)}


def demo():
    rank, ev = {"0427/A": {5}}, {"0427/B"}
    assert wanted("GyroVD_Syn_train/0427/A/blur/000005_1_2_3_avg9_blur.png", rank, ev)
    assert wanted("GyroVD_Syn_train/0427/A/meta_info/gyro.csv", rank, ev)
    assert not wanted("GyroVD_Syn_train/0427/A/blur/000006_1_2_3_avg9_blur.png", rank, ev)
    assert not wanted("GyroVD_Syn_train/0427/A/blur/000050_1_2_3_avg9_blur.png", rank, ev)
    assert wanted("GyroVD_Syn_train/0427/B/rot/000099_1_2_3_avg9_blur.npy", rank, ev)
    assert not wanted("GyroVD_Syn_train/0427/C/gt/000005_1_2_3_avg9_gt.png", rank, ev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/v1-dev-pack.json"))
    args = parser.parse_args()
    demo()
    splits = json.loads(SPLITS.read_text())
    rank = {v: set() for v in splits["rank_videos"]}
    for video, index in splits["rank_frames"]:
        rank[video].add(index)
    eval_videos = set(splits["eval_videos"])
    recorded = json.loads(Path("reports/v1-train-subset.json").read_text())["file_sha256"]
    want = expected(recorded, rank, eval_videos)
    args.dest.mkdir(parents=True, exist_ok=False)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{PART}"
    stream = Counting(urllib.request.urlopen(url))
    pending, got, bad = set(rank) | eval_videos, {}, []
    current = None
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            key = video_of(member.name)
            if key is None:
                continue
            if key[1] != current:
                pending.discard(current)
                if not pending:
                    break
                current = key[1]
                if current in rank or current in eval_videos:
                    print("VIDEO", current, f"{stream.read_bytes / 1e9:.2f} GB", flush=True)
            if member.isfile() and wanted(member.name, rank, eval_videos):
                archive.extract(member, args.dest, filter="data")
                name = member.name.removeprefix("./")
                got[name] = hashlib.sha256((args.dest / name).read_bytes()).hexdigest()
                if got[name] != want.get(name):
                    bad.append(name)
    missing = sorted(set(want) - set(got))
    checks = {
        "all_23_passed": not pending,
        "no_sha_mismatch_or_unrecorded": not bad,
        "none_missing": not missing,
        "rank_files": sum(video_of(k)[1] in rank for k in got),
        "eval_files": sum(video_of(k)[1] in eval_videos for k in got),
    }
    report = {
        "source": {"repo": REPO, "revision": REVISION, "file": PART},
        "compressed_bytes_read": stream.read_bytes,
        "checks": checks,
        "bad": bad[:20],
        "missing": missing[:20],
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    ok = checks["all_23_passed"] and not bad and not missing
    print("STREAM_DONE", "OK" if ok else "FAIL", json.dumps(checks), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
