#!/usr/bin/env python3
"""Zero-shot pose count: does N derived from our own H match or beat N borrowed upstream?

The new H reused the pose count computed from the upstream generator's motion field.
geometry.pose_count derives N from the gyro, intrinsics and exposure alone. Same forward
floor as path_alignment, on training pairs, common valid support minus sat_mask regions.

RULE, fixed before the first run:

  Variants  N_up    upstream-field mean path / 2 px (the count the new H used so far)
            N_med   pose_count(quantile=0.5), 2 px
            N_p95   pose_count(quantile=0.95), 2 px  (candidate default: edges at 2 px)
  Report    mean N (cost), mean floor, and the per-case floor ratio to N_up (mean, CI).
  ADOPT     N_p95 as the default if its ratio CI upper bound <= 1.00 (no regression);
            else keep N_up and report why.

    uv run --frozen python examples/zero_shot_count.py --root data/GyroBlur-Synth --limit 40
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur


def run(root, limit, output):
    root = Path(root)
    sharp_dir, blur_dir, sat_dir = (root / f"train/{d}" for d in ("sharp", "avg_blur", "sat_mask"))
    found = sorted(p.stem for p in listing(sharp_dir.glob("*.png")) if (blur_dir / p.name).exists())
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    read = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255  # noqa: E731
    k = torch.tensor(K, dtype=torch.float64)
    names = ("N_up", "N_med", "N_p95")
    counts, floors = {n: [] for n in names}, {n: [] for n in names}
    for case in ids:
        sharp, blur, sat = (read(d / f"{case}.png") for d in (sharp_dir, blur_dir, sat_dir))
        shape, s = blur.shape[:2], starts[int(case) - 1]
        times = torch.tensor((stream_t[s : s + 11] - stream_t[s]) * 1e-9, dtype=torch.float64)
        gyro = torch.tensor(stream_w[s : s + 11], dtype=torch.float64)
        end = float(times[-1])
        n = {
            "N_up": len(
                generate(stream_t[s : s + 11], stream_w[s : s + 11], K, shape)
                .operator(spacing=2.0, intrinsics=K)
                .weights
            ),
            "N_med": pose_count(times, gyro, k, 0.0, end, shape, quantile=0.5),
            "N_p95": pose_count(times, gyro, k, 0.0, end, shape, quantile=0.95),
        }
        ops = {}
        for name, count in n.items():
            h, w = exposure_homographies(times, gyro, k, 0.0, end, samples=count)
            ops[name] = MotionBlur(h.float(), w.float(), shape)
        mask = np.logical_and.reduce([o.mask.numpy() for o in ops.values()])
        mask &= ~(sat.max(axis=-1) > 0)
        y = blur @ LUMA
        for name, op in ops.items():
            with torch.no_grad():
                pred = op.forward(torch.from_numpy(sharp @ LUMA)[None]).numpy()[0]
            floors[name].append(float(np.sqrt(np.mean((pred - y)[mask] ** 2))))
            counts[name].append(n[name])
        print(case, " ".join(f"{m} {n[m]:3d} {floors[m][-1]:.5f}" for m in names), flush=True)
    rng = np.random.default_rng(0)
    summary = {}
    for name in names:
        ratio = np.array(floors[name]) / np.array(floors["N_up"])
        draws = [ratio[rng.integers(0, len(ratio), len(ratio))].mean() for _ in range(4000)]
        summary[name] = {
            "mean_count": float(np.mean(counts[name])),
            "mean_floor": float(np.mean(floors[name])),
            "ratio_to_N_up": float(ratio.mean()),
            "ratio_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        }
    adopt = summary["N_p95"]["ratio_ci95"][1] <= 1.0
    report = {"cases": len(ids), "adopt_N_p95": bool(adopt), "summary": summary,
              "per_case": {"ids": ids, "counts": counts, "floors": floors}}  # fmt: skip
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", default="reports/zero-shot-count.json")
    args = parser.parse_args()
    run(args.root, args.limit, args.output)
