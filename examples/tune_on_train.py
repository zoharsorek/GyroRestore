#!/usr/bin/env python3
"""Exploratory schedule diagnosis on GyroBlur-Synth *training* cases.

Development work, not a benchmark result. Protocol 008 forbids parameter search on the
test split, so every case here comes from `train/`, which ships no camera motion field —
the operator is therefore built from the raw gyro window, exercising the path the
released-CMF experiments bypass.

Two knobs are swept against the blurred input as the reference point to beat:

  noise_sigma  ends the DPIR level ladder, so it sets how hard the last stages denoise
  multiplier   scales every stage penalty; 4 is the maximum data-fidelity setting and
               the one the frozen runs use

A setting is only interesting if it beats the blurred input on PSNR *and* SSIM.

`--spacing` builds the operator at a pose density instead of the nine raw samples, so
sigma can be re-derived at whatever density the spacing selection settles on rather
than at a density that will not run.

    uv run --frozen python examples/tune_on_train.py --cases 000001,000002
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.input_audit import LUMA, K  # single existing home
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions


def load_case(root, case, starts, times, rates):
    """Sharp/blurred luminance plus an operator built from this case's gyro window."""
    sharp = np.array(Image.open(root / f"train/sharp/{case}.png").convert("RGB"), np.float32) / 255
    blur = (
        np.array(Image.open(root / f"train/avg_blur/{case}.png").convert("RGB"), np.float32) / 255
    )
    shape = sharp.shape[:2]
    start = starts[int(case) - 1]
    field = generate(times[start : start + 11], rates[start : start + 11], K, shape)
    return sharp @ LUMA, blur @ LUMA, field, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="ircnn_gray.pth")
    parser.add_argument("--cases", default="000001,000002")
    parser.add_argument("--sigmas", default="0.01,0.03,0.06")
    parser.add_argument("--multipliers", default="0.25,1,4")
    parser.add_argument("--cg-steps", type=int, default=300)
    parser.add_argument(
        "--spacing",
        type=float,
        help="pixels between consecutive poses; omit for the nine raw gyro samples",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    starts = [
        int(x)
        for x in (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])

    sigmas = [float(v) for v in args.sigmas.split(",")]
    multipliers = [float(v) for v in args.multipliers.split(",")]
    results = []

    for case in args.cases.split(","):
        sharp, blur, field, start = load_case(args.root, case, starts, times, rates)
        built = field.operator(spacing=args.spacing, intrinsics=K)
        mask = built.mask
        operator = MotionBlur(
            built.homographies.to(device),
            built.weights.to(device),
            built.shape,
            mask=mask.to(device),
        )
        observed = torch.from_numpy(blur)[None].to(device)

        baseline = regions(blur, sharp, mask.numpy())["full"]
        poses = len(built.weights)
        print(
            f"\n=== case {case}  start {start}  shape {sharp.shape}  device {device}  poses {poses}"
        )
        print(f"    blurred input: {baseline['psnr_db']:.3f} dB  SSIM {baseline['ssim']:.4f}")
        results.append(
            {
                "case": case,
                "poses": poses,
                "setting": "input",
                "sigma": None,
                "multiplier": None,
                "psnr_db": baseline["psnr_db"],
                "ssim": baseline["ssim"],
            }
        )

        for sigma in sigmas:
            model = PenaltyHQS(
                load_stages(args.checkpoint, schedule(sigma, 8)[1], device=device),
                noise_sigma=sigma,
                cg_steps=args.cg_steps,
            ).to(device)
            for multiplier in multipliers:
                started = time.perf_counter()
                try:
                    with torch.no_grad():
                        prediction, solves = model(
                            observed, operator, multiplier=multiplier, diagnostics=True
                        )
                    prediction = prediction.cpu().numpy()[0]
                    failure = None
                except RuntimeError as error:
                    prediction, solves, failure = blur, [], str(error)
                score = regions(prediction, sharp, mask.numpy())["full"]
                wins = score["psnr_db"] > baseline["psnr_db"] and score["ssim"] > baseline["ssim"]
                print(
                    f"    sigma {sigma:<5} mult {multiplier:<5} "
                    f"{score['psnr_db']:7.3f} dB ({score['psnr_db'] - baseline['psnr_db']:+.3f})  "
                    f"SSIM {score['ssim']:.4f} ({score['ssim'] - baseline['ssim']:+.4f})  "
                    f"{time.perf_counter() - started:5.1f}s  {'BEATS INPUT' if wins else ''}"
                    f"{' FAILED: ' + failure if failure else ''}",
                    flush=True,
                )
                results.append(
                    {
                        "case": case,
                        "poses": poses,
                        "setting": "restored",
                        "sigma": sigma,
                        "multiplier": multiplier,
                        "psnr_db": score["psnr_db"],
                        "ssim": score["ssim"],
                        "d_psnr": score["psnr_db"] - baseline["psnr_db"],
                        "d_ssim": score["ssim"] - baseline["ssim"],
                        "beats_input": bool(wins),
                        "failure": failure,
                        "converged": all(s["converged"] for s in solves) if solves else None,
                    }
                )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "scope": "exploratory training-split diagnosis; not a benchmark",
                    "device": device,
                    "cg_steps": args.cg_steps,
                    "spacing": args.spacing,
                    "motion_source": "generated from raw gyro; train ships no camera motion field",
                    "rows": results,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
