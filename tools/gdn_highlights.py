"""Attribute released-input squared error by sensor coordinates after frozen inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb
from gdn_gyro_audit import IDS, METHODS, ROOT, restore
from paper_results import official_model

from gyrorestore.pipeline import Restorer

REGIONS = ("all", "highlight", "other")


def score(data, frame, predictions):
    filename = f"{frame:06}.png"
    truth = read_rgb(data / "sharp" / filename).astype(np.int32)
    highlighted = read_rgb(data / "sat_mask" / filename).any(-1)
    total = highlighted.size
    marked = int(highlighted.sum())
    rows = {key: {"pixels": n} for key, n in zip(REGIONS, (total, marked, total - marked))}
    for method, prediction in predictions.items():
        squared = (prediction - truth) ** 2
        all_sse = int(squared.sum(dtype=np.int64))
        marked_sse = int(squared[highlighted].sum(dtype=np.int64))
        for region, value in zip(REGIONS, (all_sse, marked_sse, all_sse - marked_sse)):
            rows[region][method] = value
    return rows


def summarize(out):
    with (ROOT / "benchmarks/gyroblur-synth.csv").open() as f:
        baseline = {(int(r["frame"]), r["method"]): float(r["psnr"]) for r in csv.DictReader(f)}
    blocks = json.loads((ROOT / "reproduction/records/s77-e1-prep/blocks.json").read_text())[
        "blocks"
    ]
    tags = np.array([blocks[str(i)] for i in IDS])
    groups = np.unique(tags)
    draws = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    panels = {region: [] for region in REGIONS}
    replay_gaps = []
    with (out / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame", "region", "pixels", *[m + "_sse" for m in METHODS]])
        for frame in IDS:
            rows = json.loads((out / "rows" / f"{frame:06}.json").read_text())
            for region, row in rows.items():
                values = [row[k] for k in ("pixels", *METHODS)]
                writer.writerow([frame, region, *values])
                panels[region].append(values)
            for name, key in (("gdn", "gdn"), ("trees", "selected")):
                psnr = 10 * np.log10(255**2 * 3 * rows["all"]["pixels"] / rows["all"][name])
                replay_gaps.append(abs(psnr - baseline[(frame, key)]))
    largest_gap = float(max(replay_gaps))
    if largest_gap > 0.01:
        raise ValueError(f"Released-PSNR replay differs from archived scores by {largest_gap} dB")
    summary = {"frames": len(IDS), "max_replay_gap_db": largest_gap, "regions": {}}
    for region, rows in panels.items():
        frame_sums = np.asarray(rows, dtype=np.int64)
        sums = frame_sums.sum(0)
        per_group = np.stack([frame_sums[tags == group].sum(0) for group in groups])
        sampled = per_group[draws].sum(1)
        result = {
            "pixels": int(sums[0]),
            "frames_with_region": int((frame_sums[:, 0] > 0).sum()),
            "pooled_psnr": (10 * np.log10(255**2 * 3 * sums[0] / sums[1:])).tolist(),
        }
        for index, method in ((2, "core"), (3, "trees")):
            delta = 10 * np.log10(sums[1] / sums[index])
            boot = 10 * np.log10(sampled[:, 1] / sampled[:, index])
            result[method + "_vs_gdn"] = {
                "gain_db": float(delta),
                "interval": np.percentile(boot, [2.5, 97.5]).tolist(),
                "sse_reduction_percent": float(100 * (1 - sums[index] / sums[1])),
            }
        summary["regions"][region] = result
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="official GyroBlur-Synth test folder")
    parser.add_argument("out", type=Path)
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Restorer(args.checkpoint)
    gdn = official_model(args.gdn)
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    for frame in IDS:
        path = args.out / "rows" / f"{frame:06}.json"
        if path.exists():
            continue
        img = read_rgb(args.data / "avg_blur" / f"{frame:06}.png")
        field = np.load(args.data / "camera_motion_field" / f"{frame:06}.npy")
        images = restore(img, field, gdn, model, coarse_control=False)
        rows = score(args.data, frame, images)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows, allow_nan=False) + "\n")
        temporary.replace(path)
        if frame % 64 == 0:
            print(f"Scored {frame}/640", flush=True)
    summarize(args.out)
    print("Completed all 640 released frames", flush=True)


if __name__ == "__main__":
    main()
