#!/usr/bin/env python3
"""V1 like-for-like: GyroDeblurNet (B6, zero-shot) vs our pipeline on the same GyroVD-Syn frames.

PROTOCOL (002 Amendment 4), committed before any frame of this set is read:

  Videos    stream GyroVD_Syn_train (rimchang/GyroDVD @ 874aec86, parts read in order as one
            gzip tar stream) and keep the first 20 COMPLETE videos that are not among
            reports/v1-train-subset.json's 43. Neither arm trained on GyroVD. The kept IDs
            join the permanent training exclusions; every extracted file is SHA-256'd.
  Frames    per video, the official scored frames (sorted blur frames minus the first and
            last 2), then 5 by random.Random(f"v1-lfl:{video}").sample, sorted. 100 frames.
  Inputs    benchmark.read_gyrodvd_frame: linear portrait RGB (stored ** 2.2), the full
            gyro stream, exposure [first start, last end]. Calibration is the release's
            placeholder for BOTH arms: V1_K, camera_from_imu diag(1, -1, -1), no t_d/bias.
  B0        the blurry input.
  B6        official GyroBlur-Synth checkpoint, its released generator at V1_K and the
            portrait resolution, on 11 gyro samples linearly interpolated at 11 evenly
            spaced times over the exposure (the generator's fixed input), camera frame;
            field passed twice. Linear input, as in its training data.
  Ours      gate_g.Frame (A2 analytic H, pose_count, valid-mask support), colour DRUNet DPIR,
            CG cap 300, blind sigma over the support.
  Score     sRGB bytes = round(clip(out) ** (1/2.2) x 255), the release's output encoding;
            benchmark.gyrodvd_metrics (official PSNR/SSIM vs the stored GT) and LPIPS
            (pyiqa==0.1.16 'lpips', AlexNet v0.1, bytes / 255, weight hashes recorded).
  Analysis  per-frame paired differences ours - B6 and ours - B0; analysis.paired_groups with
            group = video, 10,000 draws, seed 0. Descriptive; labelled "train-split videos,
            same capture days as V1 test (002 part 1 B2)". Not the F2 co-primary V1 test.
  Failures  an arm failing on a frame is recorded and that frame is dropped from every
            contrast; counts reported. No retries, no selection.
  Device    one A100 (V1's reference device for every later V1 comparison, e.g. 016).
            First stage: B6 G6 check on 3 non-dev S train IDs vs the committed MPS outputs,
            |dPSNR| <= 0.01 dB, else abort before any V1 frame is read.

    python examples/v1_like_for_like.py --stream-to DIR      # stream + record IDs
    python examples/v1_like_for_like.py --run DIR --gdn CKPT --drunet CKPT --out-dir OUT
    python examples/v1_like_for_like.py --summarise OUT
"""

import argparse
import hashlib
import http.client
import json
import random
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from v1_train_subset import PART, REPO, REVISION, Counting, video_of  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.analysis import paired_groups  # noqa: E402
from gyrorestore.benchmark import (  # noqa: E402
    V1_CAMERA_FROM_IMU,
    V1_K,
    gyrodvd_metrics,
    read_gyrodvd_frame,
)
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402

VIDEOS, FRAMES = 20, 5
ARMS = ("b0", "b6", "ours")


class Chain:
    """The archive's parts read in order as one byte stream.

    A dropped connection resumes the same part at its byte offset (HTTP Range) instead of
    skipping to the next part; a part ends only when its Content-Length has been read.
    """

    def __init__(self):
        self.part, self.offset = 0, 0
        self._open()

    def _open(self):
        name = PART.replace("part-000", f"part-{self.part:03d}")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        for attempt in range(8):
            try:
                request = urllib.request.Request(url)
                if self.offset:
                    request.add_header("Range", f"bytes={self.offset}-")
                self.raw = urllib.request.urlopen(request, timeout=120)
                self.length = self.offset + int(self.raw.headers["Content-Length"])
                return
            except OSError as error:
                print("reopen failed", name, self.offset, error, flush=True)
                time.sleep(2**attempt)
        raise RuntimeError(f"cannot open {name} at {self.offset}")

    def read(self, size=-1):
        while True:
            try:
                data = self.raw.read(size)
            except (OSError, http.client.HTTPException) as error:
                print("read failed, resuming", self.part, self.offset, error, flush=True)
                data = b""
            if data:
                self.offset += len(data)
                return data
            if self.offset < self.length:  # short read: resume this part
                self._open()
            else:
                self.part, self.offset = self.part + 1, 0
                self._open()


def stream(dest):
    excluded = set(
        json.loads(Path("reports/v1-train-subset.json").read_text())["excluded_from_training"]
    )
    dest.mkdir(parents=True, exist_ok=False)
    source = Counting(Chain())
    kept, hashes, current = [], {}, None
    with tarfile.open(fileobj=source, mode="r|gz") as archive:
        for member in archive:
            key = video_of(member.name)
            if key is None or key[1] in excluded:
                continue
            if current is not None and key != current:
                kept.append(current)
                print(len(kept), current[1], f"{source.read_bytes / 1e9:.2f} GB", flush=True)
                if len(kept) >= VIDEOS:
                    current = key
                    break
            current = key
            archive.extract(member, dest, filter="data")
            if member.isfile():
                hashes[member.name] = hashlib.sha256((dest / member.name).read_bytes()).hexdigest()
    if current not in kept:  # cut off by the stop: incomplete, deleted, not listed
        shutil.rmtree(dest / "GyroVD_Syn_train" / current[1], ignore_errors=True)
        hashes = {k: v for k, v in hashes.items() if video_of(k) != current}
    report = {
        "source": {"repo": REPO, "revision": REVISION, "first_part": PART},
        "compressed_bytes_read": source.read_bytes,
        "videos": [{"day": d, "id": v} for d, v in kept],
        "days": sorted({d for d, _ in kept}),
        "excluded_from_training": [v for _, v in kept],
        "frames": {v: frames(dest / "GyroVD_Syn_train" / v, v) for _, v in kept},
        "file_sha256": hashes,
    }
    (dest / "v1-like-for-like-set.json").write_text(json.dumps(report, indent=1) + "\n")
    print(len(kept), "videos,", report["days"])


def frames(video_dir, video):
    indices = sorted(int(p.name[:6]) for p in listing((video_dir / "blur").glob("*_blur.png")))
    return sorted(random.Random(f"v1-lfl:{video}").sample(indices[2:-2], FRAMES))


def gdn_field(data, shape):
    """11 samples at evenly spaced exposure times (integer ns), IMU -> camera frame."""
    query = np.linspace(data["start"], data["end"], 11)
    rates = np.stack([np.interp(query, data["times"], data["rates"][:, a]) for a in range(3)], 1)
    field = generate(
        np.round(query * 1e9).astype(np.int64), rates @ V1_CAMERA_FROM_IMU.T, V1_K, shape
    )
    return torch.from_numpy(field.vectors).permute(2, 0, 1).float().contiguous()


def run(args):
    import pyiqa

    device = torch.device("cuda")
    gate_g.CACHE = args.cache_entries
    gdn = gyrodeblur.load_network(args.gdn, device="cuda")
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    lpips = pyiqa.create_metric("lpips", device=device)
    weights = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in listing(Path(torch.hub.get_dir()).rglob("*.pth"))}  # fmt: skip
    spec = json.loads((args.run / "v1-like-for-like-set.json").read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(x)["key"] for x in rows_path.read_text().splitlines()}
    for video, indices in spec["frames"].items():
        folder = args.run / "GyroVD_Syn_train" / video
        for index in indices:
            key = f"{video}/{index:06d}"
            if key in done:
                continue
            began, row = time.perf_counter(), {"key": key, "video": video, "index": index}
            reference = gate_g.stored_reference(folder, index)
            outputs = {}
            try:
                data = read_gyrodvd_frame(folder, index)
                y = torch.from_numpy(data["blur"]).permute(2, 0, 1).contiguous().to(device)
                outputs["b0"] = y
                outputs["b6"] = gyrodeblur.predict(
                    gdn, y, gdn_field(data, data["blur"].shape[:2]).to(device)
                )
                frame = gate_g.Frame(folder, index, device)
                outputs["ours"], row["nonconverged"] = gate_g.restore(
                    frame, torch.zeros(7, dtype=torch.float64), None, dru
                )
                row["poses"] = frame.poses
            except (ValueError, RuntimeError) as error:
                row["error"] = str(error)
            for arm, out in outputs.items():
                encoded = gate_g.srgb_bytes(out)
                row[arm] = gyrodvd_metrics(encoded, reference)
                with torch.no_grad():
                    pred = (
                        torch.from_numpy(encoded).permute(2, 0, 1)[None].float().div(255).to(device)
                    )
                    gt = (
                        torch.from_numpy(np.rot90(reference, -1).copy())
                        .permute(2, 0, 1)[None]
                        .float()
                        .div(255)
                        .to(device)
                    )
                    row[arm]["lpips"] = float(lpips(pred, gt))
            row["seconds"] = time.perf_counter() - began
            with rows_path.open("a") as out:
                out.write(json.dumps(row) + "\n")
            print(
                key,
                {a: round(row[a]["psnr_db"], 2) for a in ARMS if a in row},
                f"{row['seconds']:.0f} s",
                flush=True,
            )
    (args.out_dir / "meta.json").write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "pyiqa": pyiqa.__version__,
                "lpips_weights_sha256": weights,
            },
            indent=1,
        )
        + "\n"
    )


def summarise(folder):
    rows = [json.loads(x) for x in (folder / "rows.jsonl").read_text().splitlines()]
    ok = [r for r in rows if all(a in r for a in ARMS)]
    summary = {
        "frames": len(rows),
        "failed": len(rows) - len(ok),
        "videos": len({r["video"] for r in ok}),
    }
    for metric in ("psnr_db", "ssim", "lpips"):
        summary[metric] = {a: float(np.mean([r[a][metric] for r in ok])) for a in ARMS}
        for base in ("b6", "b0"):
            pairs = [
                {"id": r["key"], "group": r["video"], "seed": 0,
                 "ours": r["ours"][metric], "baseline": r[base][metric]}
                for r in ok
            ]  # fmt: skip
            summary[metric][f"ours_minus_{base}"] = paired_groups(pairs)
    print(json.dumps(summary, indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-to", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--summarise", type=Path)
    parser.add_argument("--gdn")
    parser.add_argument("--drunet")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--cache-entries", type=int, default=400_000_000)
    args = parser.parse_args()
    if args.stream_to:
        stream(args.stream_to)
    elif args.run:
        run(args)
    else:
        summarise(args.summarise)


if __name__ == "__main__":
    main()
