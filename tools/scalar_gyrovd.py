"""Evaluate the source-fitted scalar correction on the complete GyroVD-Syn test release."""

import argparse
import csv
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from gyrovd_cuda import CudaRestorer
from gyrovd_test import RECORDS, VIDEOS, calc_scores, encode, pairs, prepare
from scalar_control import components, load_gain, scalar_image
from scorecard import BENCHMARKS

from gyrorestore.initializer import sha256

METHODS = ("initializer", "scalar", "pre_tree")
METRICS = ("psnr", "ssim")
SCORES = [f"{m}_{k}" for m in METHODS for k in METRICS]
COLUMNS = ["video", "frame", "official", *SCORES]


def archived_scores():
    path = BENCHMARKS / "gyrovd-test.csv"
    expected = json.loads((RECORDS / "gyrovd-test-summary.json").read_text())["csv_sha256"]
    if sha256(path) != expected:
        raise ValueError("GyroVD reference score checksum mismatch")
    with path.open() as stream:
        return {(r["video"], int(r["frame"])): r for r in csv.DictReader(stream)}


def parity(row, reference):
    arc = reference[row["video"], int(row["frame"])]
    delta = np.array(
        [
            [float(row[f"{method}_{m}"]) - float(arc[f"{old}_{m}"]) for m in METRICS]
            for method, old in (("initializer", "gdn"), ("pre_tree", "hybrid"))
        ]
    )
    if not (abs(delta) <= [0.02, 0.0005]).all():
        raise ValueError(f"Score replay mismatch at {row['video']} frame {row['frame']}: {delta}")
    return delta


def resume(path, video, reference):
    rows = {}
    if path.exists():
        with path.open() as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                raise ValueError(f"Invalid scalar score columns at {path}")
            for row in reader:
                frame = int(row["frame"])
                if (
                    row["video"] != video
                    or frame in rows
                    or not 1 <= frame <= 100
                    or int(row["official"]) != int(3 <= frame <= 98)
                    or not np.isfinite([float(row[k]) for k in SCORES]).all()
                ):
                    raise ValueError(f"Invalid scalar score row at {path}")
                parity(row, reference)
                rows[frame] = row
    return rows


def save_frame(path, video, rows, frame, scores, reference):
    row = dict(video=video, frame=frame, official=int(3 <= frame <= 98))
    for method, (psnr, ssim) in scores.items():
        row.update({method + "_psnr": psnr, method + "_ssim": ssim})
    if not np.isfinite([row[k] for k in SCORES]).all():
        raise ValueError(f"Nonfinite score for {video} frame {frame}")
    parity(row, reference)
    rows[frame] = row
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows[i] for i in sorted(rows))
    tmp.replace(path)


@torch.inference_mode()
def score_video(directory, path, video, reference, model, decode, gain):
    rows = resume(path, video, reference)
    if len(rows) < 100:
        todo = [p for i, p in enumerate(pairs(directory), 1) if i not in rows]
        sensor = np.loadtxt(directory / "meta_info/gyro.csv", delimiter=",")
        stamps = np.rint(sensor[:, 3]).astype("int64")
        if not (np.diff(stamps) > 0).all() or not np.isfinite(sensor).all():
            raise ValueError(f"Invalid gyro stream in {video}")
        rates = sensor[:, :3]
        print(f"Scoring {video} ({len(todo)} frames remaining)", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            nxt = pool.submit(prepare, todo[0], stamps, rates)
            previous = None
            for n in range(len(todo)):
                frame, image, target, geometry, field = nxt.result()
                if n + 1 < len(todo):
                    nxt = pool.submit(prepare, todo[n + 1], stamps, rates)
                cmf = torch.from_numpy(field).to("cuda")
                y = decode[torch.from_numpy(image).to("cuda", dtype=torch.long)]
                y = y.permute(2, 0, 1).contiguous()
                observed = y.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                initial, direction, pre_tree = components(model, y, observed, cmf, geometry)
                predictions = dict(
                    initializer=encode(initial),
                    scalar=encode(scalar_image(initial, direction, gain)),
                    pre_tree=encode(pre_tree),
                )
                if previous is not None:
                    old_frame, future = previous
                    save_frame(path, video, rows, old_frame, future.result(), reference)
                previous = frame, pool.submit(calc_scores, target, predictions)
            old_frame, future = previous
            save_frame(path, video, rows, old_frame, future.result(), reference)
    drift = np.mean([parity(row, reference) for row in rows.values()], axis=0)
    if len(rows) != 100 or not (abs(drift) <= [0.002, 0.0001]).all():
        raise ValueError(f"Sequence score replay mismatch in {video}: {drift}")
    print(f"Verified {video} (100 frames)", flush=True)


def run(args):
    gain = load_gain(args.fit)
    reference = archived_scores()
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit_copy = args.output / "fit.json"
        if fit_copy.exists():
            if sha256(fit_copy) != sha256(args.fit):
                raise ValueError("Stored scores refer to a different fit record")
        elif any(args.output.glob("VID_*.csv")):
            raise ValueError("Missing fit.json for existing scores")
        else:
            tmp = fit_copy.with_suffix(".tmp")
            tmp.write_bytes(args.fit.read_bytes())
            tmp.replace(fit_copy)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        model = CudaRestorer(args.checkpoint)
        decode = torch.linspace(0, 1, 256, device="cuda").pow(2.2)
        for video in [args.video] if args.video else VIDEOS:
            score_video(
                args.dataset / video,
                args.output / (video.split("/")[1] + ".csv"),
                video,
                reference,
                model,
                decode,
                gain,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runner = parser.add_subparsers(dest="command", required=True).add_parser("run")
    runner.add_argument("dataset", type=Path)
    runner.add_argument("output", type=Path)
    runner.add_argument("--checkpoint", type=Path, required=True)
    runner.add_argument("--fit", type=Path, required=True)
    runner.add_argument("--video", choices=VIDEOS)
    run(parser.parse_args())
