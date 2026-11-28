"""Fit a single source-only backprojection gain and score the full GyroBlur-Synth test."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import read_rgb
from gyrovd_cuda import CudaRestorer
from scalar_control import components, load_gain, scalar_image
from trajectory_control import pixels, score_case

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "reproduction/records/readout-split.json"
ARMS = ("initializer", "scalar", "pre_tree")
METRICS = ("psnr", "ssim")
COLUMNS = ["frame"] + [f"{arm}_{metric}" for arm in ARMS for metric in METRICS]


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def cuda_chw(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float().cuda()


def crop_field(poses):
    """Encode nine measured crop homographies as eight consecutive half-grid displacements."""
    coords = torch.arange(0, 256, 2, dtype=torch.float64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    grid = torch.stack([xx, yy, torch.ones_like(xx)], -1)
    projected = torch.einsum("kij,hwj->khwi", torch.linalg.inv(torch.from_numpy(poses)), grid)
    coords = projected[..., :2] / projected[..., 2:]
    return torch.cat(list(coords.diff(dim=0)), -1).permute(2, 0, 1).float().contiguous()


@torch.inference_mode()
def fit(args, model):
    train = json.loads(SPLIT.read_text())["train"]
    if len(train) != 320 or len(set(train)) != 320:
        raise ValueError("Expected 320 distinct historical readout training frames.")
    if args.output.exists():
        raise FileExistsError(f"Gain already frozen at {args.output}.")
    stats = []
    for i in train:
        for n in (0, 1):
            with np.load(args.inputs / "train" / f"{i:06}-{n}.npz") as z:
                y = z["y"].astype(np.float32)
                if y.shape != (256, 256, 3) or z["x"].shape != y.shape:
                    raise ValueError("Unexpected training crop dimensions.")
                observed = np.rint(y.clip(0, 1) * 255).astype(np.uint8)
                init, direction, _ = components(
                    model, cuda_chw(y), observed, crop_field(z["gdn"]).cuda(), z["h"]
                )
                sl = np.s_[32:-32:4, 32:-32:4]
                x = z["x"][sl].astype(np.float64) / 255
                init = init.permute(1, 2, 0)[sl].cpu().double().numpy()
                s = direction.permute(1, 2, 0)[sl].cpu().double().numpy()
                e = x - init
                stats.append(
                    {
                        "frame": i,
                        "crop": n,
                        "top": int(z["top"]),
                        "left": int(z["left"]),
                        "sample_count": s.size,
                        "s_target": float(np.sum(s * e)),
                        "s_squared": float(np.sum(s * s)),
                        "target_squared": float(np.sum(e * e)),
                    }
                )
        if len(stats) % 64 == 0:
            print(f"Fit {len(stats)}/640 crops", flush=True)
    totals = {
        k: sum(r[k] for r in stats)
        for k in ("sample_count", "s_target", "s_squared", "target_squared")
    }
    if totals["sample_count"] != 320 * 2 * 48 * 48 * 3 or totals["s_squared"] <= 0:
        raise ValueError("Incomplete training statistics or zero-energy correction.")
    alpha = max(0.0, totals["s_target"] / totals["s_squared"])
    result = dict(
        alpha=alpha,
        train_frames=len(train),
        train_crops=len(stats),
        split_sha256=sha256(SPLIT.read_bytes()).hexdigest(),
        train_rgb_samples=totals["sample_count"],
        statistics=totals,
        crops=stats,
    )
    atomic_json(args.output, result)
    print(f"Froze alpha={alpha:.12g} from {len(stats)} training crops", flush=True)


def source_input(dataset, i):
    name = f"{i:06}"
    observed = read_rgb(dataset / "avg_blur" / (name + ".png"))
    delta = np.load(dataset / "field_delta" / (name + ".npy"))
    if delta.dtype != np.uint32 or delta.shape != (16, 360, 640):
        raise ValueError(f"Bad lossless field encoding at frame {name}")
    field = delta.cumsum(axis=-1, dtype=np.uint32).view(np.float32)
    return observed, field, np.load(dataset / "geometry" / (name + ".npy"))


def write_scores(i, data, images, record_dir, gain_hash):
    scores = score_case(i, data, images)
    row = {"frame": i, "gain_sha256": gain_hash}
    for arm in ARMS:
        row.update(zip((f"{arm}_{k}" for k in METRICS), scores[arm], strict=True))
    atomic_json(record_dir / f"{i:06}.json", row)


def collect(record_dir, destination, gain_hash):
    rows = []
    for i in range(1, 641):
        path = record_dir / f"{i:06}.json"
        if not path.exists():
            return
        row = json.loads(path.read_text())
        if row.pop("gain_sha256") != gain_hash or row["frame"] != i:
            raise ValueError(f"Mixed fit records or misidentified frame {i}.")
        if not np.isfinite([row[k] for k in COLUMNS[1:]]).all():
            raise ValueError(f"Nonfinite result for {i}.")
        rows.append(row)
    tmp = destination.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(destination)
    print(f"Wrote {destination} for all 640 test frames", flush=True)


@torch.inference_mode()
def test(args, model):
    gain = load_gain(args.gain)
    gain_hash = sha256(args.gain.read_bytes()).hexdigest()
    data = args.inputs / "test"
    records = args.output / "rows"
    records.mkdir(exist_ok=True, parents=True)
    if not 1 <= args.first <= args.last <= 640:
        raise ValueError("Expected source frame IDs within 1..640.")
    pending = []
    for i in range(args.first, args.last + 1):
        path = records / f"{i:06}.json"
        if path.exists():
            r = json.loads(path.read_text())
            if r["gain_sha256"] != gain_hash or r["frame"] != i:
                raise ValueError(f"Stale result at {path}.")
        else:
            pending.append(i)
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(source_input, data, pending[0]) if pending else None
        prev = None
        for n, i in enumerate(pending):
            observed, field, h = read.result()
            if n + 1 < len(pending):
                read = pool.submit(source_input, data, pending[n + 1])
            x0, s, base = components(
                model, cuda_chw(observed) / 255, observed, torch.from_numpy(field).cuda(), h
            )
            images = dict(
                initializer=pixels(x0),
                scalar=pixels(scalar_image(x0, s, gain)),
                pre_tree=pixels(base),
            )
            if i in args.save_frame:
                from PIL import Image

                dst = args.output / "visuals" / f"{i:06}"
                dst.mkdir(exist_ok=True, parents=True)
                for arm, img in images.items():
                    Image.fromarray(img).save(dst / f"{arm}.png")
            if prev is not None:
                prev.result()
            prev = pool.submit(write_scores, i, data, images, records, gain_hash)
            if (n + 1) % 16 == 0:
                print(f"Source frame {i} completed", flush=True)
        if prev is not None:
            prev.result()
    collect(records, args.output / "scores.csv", gain_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("fit", "test"):
        p = modes.add_parser(mode)
        p.add_argument("inputs", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--checkpoint", required=True, type=Path)
        if mode == "test":
            p.add_argument("--gain", required=True, type=Path)
            p.add_argument("--first", default=1, type=int)
            p.add_argument("--last", default=640, type=int)
            p.add_argument("--save-frame", nargs="*", type=int, default=[])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = CudaRestorer(args.checkpoint)
    (fit if args.mode == "fit" else test)(args, model)


if __name__ == "__main__":
    main()
