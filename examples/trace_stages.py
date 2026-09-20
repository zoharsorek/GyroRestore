#!/usr/bin/env python3
"""Trace one case through all eight HQS stages, scoring every intermediate.

The final score says the restoration loses SSIM on the benchmark and gains it on training
cases; it does not say WHEN, or which half of each stage is responsible. This instruments
the real loop rather than re-implementing it: PenaltyHQS calls its denoisers as
`denoiser(solve.image[None])[0]`, so a wrapper around each one sees the data-step output
going in and the prior-step output coming out, giving both intermediates per stage.

Two motion sources, selected by the case prefix:
  test:ID    released camera motion field, as every recorded benchmark run uses
  train:ID   field generated from the raw gyro window, since train ships no field

    uv run --frozen python examples/trace_stages.py --checkpoint /path/to/ircnn_gray.pth \\
        --cases train:000001 --output runs/trace.json

The test arm is deliberately not the default. Scoring it spends disclosure that cannot
be returned, and Protocol 008 bars parameter search there; use it only for a recorded
diagnostic, never to select a setting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from gyrorestore.cmf_operator import decode
from gyrorestore.input_audit import LUMA, K  # single existing home; do not redefine
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions


class Tap(nn.Module):
    """Pass-through that records each denoiser's input and output."""

    def __init__(self, inner, sink):
        super().__init__()
        self.inner = inner
        self.sink = sink

    def forward(self, x):
        out = self.inner(x)
        self.sink.append(
            (x.detach().float().cpu().numpy()[0, 0], out.detach().float().cpu().numpy()[0, 0])
        )
        return out


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def load_case(root, spec):
    """Return sharp, blurred and the motion field for `test:ID` or `train:ID`."""
    split, case = spec.split(":")
    sharp = luminance(root / f"{split}/sharp/{case}.png")
    blur = luminance(root / f"{split}/avg_blur/{case}.png")
    if split == "test":
        field, _ = decode(
            np.load(root / f"test/camera_motion_field/{case}.npy", allow_pickle=False)
        )
        source = "released camera motion field"
    else:
        starts = [
            int(x)
            for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
        ]
        rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
        times = np.array([int(r[0]) for r in rows], np.int64)
        rates = np.array([[float(v) for v in r[1:]] for r in rows])
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        source = "generated from raw gyro"
    return sharp, blur, field, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--cases",
        default="train:000001",
        help="comma-separated split:ID; the test arm must be typed explicitly",
    )
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--multiplier", type=float, default=4.0)
    parser.add_argument("--cg-steps", type=int, default=300)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-stages", type=Path, help="write per-stage PNGs here")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    results = []

    for spec in args.cases.split(","):
        sharp, blur, field, source = load_case(args.root, spec)
        built = field.operator()
        mask = built.mask
        operator = MotionBlur(
            built.homographies.to(device),
            built.weights.to(device),
            built.shape,
            mask=mask.to(device),
        )
        observed = torch.from_numpy(blur)[None].to(device)
        numpy_mask = mask.numpy()

        model = PenaltyHQS(
            load_stages(args.checkpoint, schedule(args.sigma, 8)[1], device=device),
            noise_sigma=args.sigma,
            cg_steps=args.cg_steps,
        ).to(device)
        sink = []
        model.denoisers = nn.ModuleList([Tap(d, sink) for d in model.denoisers])

        with torch.no_grad():
            _, records = model(observed, operator, multiplier=args.multiplier, diagnostics=True)

        start = regions(blur, sharp, numpy_mask)["full"]
        print(f"\n=== {spec}   {source}   support {numpy_mask.mean() * 100:.2f}%")
        print(f"    blurred input           {start['psnr_db']:7.3f} dB   SSIM {start['ssim']:.4f}")
        print(
            f"    {'stage':<6}{'after data step':>24}"
            f"{'after prior step':>26}{'reblur':>11}{'cg':>5}"
        )

        rows = []
        for index, ((post_data, post_prior), record) in enumerate(
            zip(sink, records, strict=True), 1
        ):
            data_score = regions(post_data, sharp, numpy_mask)["full"]
            prior_score = regions(post_prior, sharp, numpy_mask)["full"]
            with torch.no_grad():
                predicted = operator.forward(torch.from_numpy(post_prior)[None].to(device))
            residual = (predicted.cpu().numpy()[0] - blur)[numpy_mask]
            reblur = float(np.sqrt(np.mean(residual**2)))
            print(
                f"    {index:<6}"
                f"{data_score['psnr_db']:9.3f} dB {data_score['ssim']:8.4f}"
                f"{prior_score['psnr_db']:11.3f} dB {prior_score['ssim']:8.4f}"
                f"{reblur:13.5f}{record['iterations']:5}"
            )
            rows.append(
                {
                    "stage": index,
                    "after_data_psnr_db": data_score["psnr_db"],
                    "after_data_ssim": data_score["ssim"],
                    "after_prior_psnr_db": prior_score["psnr_db"],
                    "after_prior_ssim": prior_score["ssim"],
                    "reblur_rmse": reblur,
                    "cg_iterations": record["iterations"],
                    "converged": record["converged"],
                }
            )
            if args.save_stages:
                out = args.save_stages / spec.replace(":", "-")
                out.mkdir(parents=True, exist_ok=True)
                for label, plane in (("data", post_data), ("prior", post_prior)):
                    Image.fromarray((np.clip(plane, 0, 1) * 255).astype(np.uint8)).save(
                        out / f"stage{index}-{label}.png"
                    )

        best = max(rows, key=lambda r: r["after_prior_ssim"])
        print(
            f"    peak SSIM {best['after_prior_ssim']:.4f} at stage {best['stage']}; "
            f"final {rows[-1]['after_prior_ssim']:.4f} "
            f"({rows[-1]['after_prior_ssim'] - best['after_prior_ssim']:+.4f} from peak, "
            f"{rows[-1]['after_prior_ssim'] - start['ssim']:+.4f} vs input)"
        )
        results.append(
            {
                "case": spec,
                "motion_source": source,
                "support": float(numpy_mask.mean()),
                "input": {"psnr_db": start["psnr_db"], "ssim": start["ssim"]},
                "sigma": args.sigma,
                "multiplier": args.multiplier,
                "stages": rows,
            }
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "scope": "per-stage diagnostic trace; not a benchmark result",
                    "device": device,
                    "cases": results,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
