"""Frozen single-image transfer on the complete public GyroVD-Syn test release."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from gyrovd import V1_CAMERA_FROM_IMU, V1_K
from paper_results import official_model
from scipy.spatial.transform import Rotation
from scorecard import BENCHMARKS

from gyrorestore.initializer import predict, sha256
from gyrorestore.pipeline import Restorer

METHODS = ("observed", "gdn", "hybrid", "trees")
COLUMNS = ["video", "frame", "official", "method", "psnr", "ssim"]
RECORDS = BENCHMARKS.parent / "reproduction/records"
VIDEOS = tuple((RECORDS / "gyrovd-test-videos.txt").read_text().splitlines())
assert len(set(VIDEOS)) == len(VIDEOS) == 77


def geometry(stamps, rates, start, end):
    if start < stamps[0] or end > stamps[-1] or start >= end:
        raise ValueError(f"Exposure [{start}, {end}] lies outside gyro coverage")
    query = np.linspace(start - stamps[0], end - stamps[0], 81)
    times = stamps - stamps[0]
    all_times = np.unique(np.r_[query, times[(times > query[0]) & (times < query[-1])]])
    indices = np.searchsorted(times, all_times[:-1], side="right") - 1
    rv = rates[indices] * (np.diff(all_times) * 1e-9)[:, None]
    accumulated = [np.eye(3)]
    for step in Rotation.from_rotvec(rv).as_matrix():
        accumulated.append(accumulated[-1] @ step)
    rot = np.stack(accumulated)[np.searchsorted(all_times, query)]
    # Relative R_wc takes a ray at exposure time to the central camera (gather warp).
    rot = V1_CAMERA_FROM_IMU @ (rot[40].T @ rot) @ V1_CAMERA_FROM_IMU.T
    return (V1_K @ rot @ np.linalg.inv(V1_K)).astype("f")


def motion_field(h, shape):
    height, width = shape
    xs = np.arange(0, width, 2, dtype="d")[None, :]
    ys = np.arange(0, height, 2, dtype="d")[:, None]
    field = np.empty((16, height // 2, width // 2), dtype="f")
    previous = None
    for i, p in enumerate(np.linalg.inv(h[::10].astype("d"))):
        denom = p[2, 0] * xs + p[2, 1] * ys + p[2, 2]
        xy = np.stack([(p[j, 0] * xs + p[j, 1] * ys + p[j, 2]) / denom for j in (0, 1)])
        if previous is not None:
            field[2 * i - 2 : 2 * i] = xy - previous
        previous = xy
    return field


def rgb(path):
    a = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if a is None:
        raise OSError(f"Cannot read {path}")
    return cv2.cvtColor(cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE), cv2.COLOR_BGR2RGB)


def prepare(pair, stamps, rates):
    source, target = pair
    num, start, _, end, *_ = source.stem.split("_")
    im = rgb(source)
    ref = rgb(target)
    if im.shape != (1920, 1080, 3) or ref.shape != im.shape:
        raise ValueError(f"Unexpected camera dimensions at {source}")
    h = geometry(stamps, rates, int(start), int(end))
    return int(num), im, ref, h, motion_field(h, im.shape[:2])


def box(a):
    return cv2.boxFilter(a, -1, (7, 7), normalize=True)


def calc_scores(reference, outputs):
    if any(im.shape != reference.shape or im.dtype != np.uint8 for im in outputs.values()):
        raise ValueError("Expected uint8 predictions matching the sharp reference")
    # Evaluate the valid interior of the 7x7 SSIM-map, as in skimage 0.17.2.
    x = reference.astype("f") / 255
    ux = box(x)
    vx = (box(x * x) - ux * ux) * (49 / 48)
    result = {}
    for name, image in outputs.items():
        y = image.astype("f") / 255
        mse = np.square(x - y).mean(dtype="d")
        uy = box(y)
        vy = (box(y * y) - uy * uy) * (49 / 48)
        cov = (box(x * y) - ux * uy) * (49 / 48)
        s = ((2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2)) / (
            (ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2)
        )
        result[name] = -10 * np.log10(mse), s[3:-3, 3:-3].mean(dtype="d")
    return result


def encode(t):
    return (
        t.clamp(0, 1)
        .pow(1 / 2.2)
        .mul(255)
        .round()
        .byte()
        .permute(1, 2, 0)
        .contiguous()
        .cpu()
        .numpy()
    )


def pairs(directory):
    source = sorted(p for p in (directory / "blur").glob("*.png") if not p.name.startswith("."))
    if [int(p.name.split("_")[0]) for p in source] != list(range(1, 101)):
        raise ValueError(f"Expected all 100 ordered frames in {directory}")
    matches = [(p, directory / "gt" / p.name.replace("_blur.png", "_gt.png")) for p in source]
    if any(not r.is_file() for _, r in matches):
        raise ValueError(f"Missing sharp targets in {directory}")
    return matches


def load_scores(path, video, complete=False):
    if not path.exists():
        return {}
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Invalid CSV columns at {path}")
        data = list(reader)
    rows = {}
    for r in data:
        i = int(r["frame"])
        m = r["method"]
        if (
            not 1 <= i <= 100
            or m not in METHODS
            or r["video"] != video
            or int(r["official"]) != int(3 <= i <= 98)
            or not np.isfinite([float(r["psnr"]), float(r["ssim"])]).all()
            or m in rows.get(i, {})
        ):
            raise ValueError(f"Invalid score row in {path}")
        rows.setdefault(i, {})[m] = r
    if any(set(m) != set(METHODS) for m in rows.values()) or (complete and len(rows) != 100):
        raise ValueError(f"Incomplete frame records in {path}")
    return rows


@torch.inference_mode()
def run(args):
    folder = args.output
    if args.first_frame_only and not args.video:
        raise ValueError("--first-frame-only requires an explicit --video")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.device == "cuda":
        from gyrovd_cuda import CudaRestorer

        model = CudaRestorer(args.checkpoint)
    else:
        model = Restorer(args.checkpoint)
    official = official_model(args.gdn, args.device)
    decode = torch.linspace(0, 1, 256, device=args.device).pow(2.2)
    runs = [args.video] if args.video else VIDEOS
    for vid in runs:
        directory = args.dataset / vid
        out = folder / (vid.split("/")[1] + ".csv")
        finished = load_scores(out, vid)
        if len(finished) == 100 or (args.first_frame_only and 1 in finished):
            continue
        pairs_to_score = [pair for i, pair in enumerate(pairs(directory), 1) if i not in finished]
        if args.first_frame_only:
            pairs_to_score = pairs_to_score[:1]
        sensor = np.loadtxt(directory / "meta_info/gyro.csv", delimiter=",")
        stamps = np.rint(sensor[:, 3]).astype("int64")
        if not (np.diff(stamps) > 0).all() or not np.isfinite(sensor).all():
            raise ValueError(f"Invalid gyro stream in {vid}")
        rates = sensor[:, :3]
        with ThreadPoolExecutor(max_workers=2) as pool, out.open("a") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(COLUMNS)

            def save(i, future):
                scores = future.result()
                writer.writerows((vid, i, int(3 <= i <= 98), m, *scores[m]) for m in METHODS)
                f.flush()

            nxt = pool.submit(prepare, pairs_to_score[0], stamps, rates)
            prev = None
            for n in range(len(pairs_to_score)):
                i, im, ref, h, field = nxt.result()
                if n + 1 < len(pairs_to_score):
                    nxt = pool.submit(prepare, pairs_to_score[n + 1], stamps, rates)
                cmf = torch.from_numpy(field).to(args.device)
                y = (
                    decode[torch.from_numpy(im).to(args.device, dtype=torch.long)]
                    .permute(2, 0, 1)
                    .contiguous()
                )
                observed = y.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                out_gdn = encode(predict(official, y, cmf))
                _, initial, base = model._hybrid_linear(y, observed, cmf, h)
                outputs = dict(
                    observed=im,
                    gdn=out_gdn,
                    hybrid=encode(base),
                    trees=encode(model._tree_finish(y, initial, base, h)),
                )
                if prev:
                    save(*prev)
                prev = i, pool.submit(calc_scores, ref, outputs)
            save(*prev)
        if args.first_frame_only:
            print(f"Scored first frame for {vid}", flush=True)
            continue
        load_scores(out, vid, complete=True)
        print(f"Completed {vid} (100 frames)", flush=True)


def summarize(args):
    collected = []
    for video in VIDEOS:
        path = args.output / (video.split("/")[1] + ".csv")
        rows = load_scores(path, video, complete=True)
        if len(rows) != 100:
            raise ValueError(f"Missing scores in {path}")
        collected.append(
            [
                [[float(rows[i][m][k]) for k in ("psnr", "ssim")] for m in METHODS]
                for i in range(1, 101)
            ]
        )
    x = np.asarray(collected)
    indices = np.random.default_rng(0).integers(0, 77, size=(10000, 77))
    summary = {}
    for tag, panel in (("official", x[:, 2:-2]), ("all_released", x)):
        means = panel.mean(axis=(0, 1))
        pairs_summary = {}
        for m in ("hybrid", "trees"):
            gap = panel[:, :, METHODS.index(m)] - panel[:, :, METHODS.index("gdn")]
            by_video = gap.mean(1)
            pairs_summary[m + "_minus_gdn"] = {
                "mean": by_video.mean(0).tolist(),
                "video_bootstrap_95": np.quantile(
                    by_video[indices].mean(1), [0.025, 0.975], axis=0
                ).T.tolist(),
                "video_wins": (by_video > 0).sum(0).tolist(),
                "frame_wins": (gap > 0).sum((0, 1)).tolist(),
            }
        summary[tag] = dict(
            frames=int(panel.shape[0] * panel.shape[1]),
            videos=77,
            metrics=["psnr", "ssim"],
            means=dict(zip(METHODS, means.tolist(), strict=True)),
            comparisons=pairs_summary,
        )
    if args.blur_sizes:
        if (
            sha256(args.blur_sizes)
            != "b1b263ff4b296afffe40553134adf9096c9d2b048ce7ae81d2c94262035ff353"
        ):
            raise ValueError("Expected the official test-frame blur statistics")
        sizes = {}
        for line in args.blur_sizes.read_text().splitlines():
            key, value = line.split()
            video, name = key.split("/")
            sizes[video, int(name.split("_")[0])] = float(value)
        size = np.asarray([[sizes[v.split("/")[1], i] for i in range(3, 99)] for v in VIDEOS])
        lo, hi = np.quantile(size, [1 / 3, 2 / 3])
        bins = {"small": size <= lo, "medium": (size > lo) & (size <= hi), "large": size > hi}
        summary["official_blur_tertiles"] = {
            k: {
                "frames": int(mask.sum()),
                "means": dict(zip(METHODS, x[:, 2:-2][mask].mean(0).tolist(), strict=True)),
            }
            for k, mask in bins.items()
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("run")
    a.add_argument("dataset", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--video", choices=VIDEOS)
    a.add_argument(
        "--first-frame-only", action="store_true", help="Score frame 1 for backend parity checks"
    )
    a.add_argument("--device", choices=("mps", "cuda"), default="mps")
    a.add_argument("--gdn", type=Path, required=True)
    a.add_argument("--checkpoint", type=Path, required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("output", type=Path)
    summary.add_argument("--blur-sizes", type=Path, help="Official per-frame blur-size text file")
    opts = parser.parse_args()
    (run if opts.mode == "run" else summarize)(opts)
