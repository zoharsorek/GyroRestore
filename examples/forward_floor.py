#!/usr/bin/env python3
"""Measure the forward-residual floor across training cases.

The floor is ||H x_true - y|| on the valid support: how well the operator reproduces the
observation from the TRUE sharp image. It needs no checkpoint and no restoration, only
the physics and the pair, so it is cheap and it is measurable on the training split alone.

Two things it settles. First, whether a single case's floor means anything — it does not
if the within-split spread is the size of any difference being read into it. Second, how
the floor compares with the noise level the solver is told to assume: HQS derives its
stage penalties from `noise_sigma`, so a floor above sigma means the solver treats the
observation as more trustworthy than it measurably is, and drives the estimate below the
residual the ground truth itself achieves.

The floor is photon noise PLUS forward-model error — discretisation, interpolation,
boundary handling, and any calibration error in the motion. Treating that sum as a scalar
sigma models correlated error as if it were independent, which is a modelling choice this
number can inform but cannot itself justify.

    uv run --frozen python examples/forward_floor.py --limit 40 --output runs/floors.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.input_audit import LUMA, K
from gyrorestore.motion_field import generate


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--sigma", type=float, default=0.01, help="the assumed level to compare")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.root
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])

    sharp_dir, blur_dir = root / "train/sharp", root / "train/avg_blur"
    ids = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())[
        : args.limit
    ]
    if not ids:
        raise SystemExit("no complete training pairs on disk yet")

    records = []
    print(f"{'case':10}{'floor':>10}{'support':>10}{'floor/sigma':>13}")
    for case in ids:
        sharp, blur = luminance(sharp_dir / f"{case}.png"), luminance(blur_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        operator = field.operator()
        mask = operator.mask.numpy()
        with torch.no_grad():
            predicted = operator.forward(torch.from_numpy(sharp)[None]).numpy()[0]
        floor = float(np.sqrt(np.mean(((predicted - blur)[mask]) ** 2)))
        records.append({"case": case, "floor": floor, "support": float(mask.mean())})
        print(f"{case:10}{floor:10.5f}{mask.mean() * 100:9.2f}%{floor / args.sigma:13.2f}")

    floors = np.array([r["floor"] for r in records])
    summary = {
        "cases": len(floors),
        "assumed_sigma": args.sigma,
        "min": float(floors.min()),
        "p50": float(np.percentile(floors, 50)),
        "max": float(floors.max()),
        "mean": float(floors.mean()),
        "within_split_spread": float(floors.max() / floors.min()),
        "all_above_sigma": bool((floors > args.sigma).all()),
        "min_ratio_to_sigma": float(floors.min() / args.sigma),
    }
    print(
        f"\n{len(floors)} training cases: floor {floors.min():.5f} to {floors.max():.5f} "
        f"(median {np.percentile(floors, 50):.5f}), within-split spread "
        f"{floors.max() / floors.min():.2f}x"
    )
    print(
        f"assumed sigma {args.sigma}: every floor above it = {summary['all_above_sigma']}; "
        f"smallest ratio {summary['min_ratio_to_sigma']:.2f}x"
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "scope": "training-split forward-residual floors; no restoration, no test data",
                    "summary": summary,
                    "rows": records,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("wrote", args.output)


if __name__ == "__main__":
    main()
