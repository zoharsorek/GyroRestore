#!/usr/bin/env python3
"""Align our geometry path with the upstream generator on GyroBlur-Synth.

The upstream generator (motion_field.generate) produced the benchmark's motion fields.
Ours (geometry.exposure_homographies) integrates body rates on SO(3) over an explicit
exposure. This measures how far apart they are, by the forward floor rms(H x_sharp - y),
on training pairs, before either is changed.

Reading of the upstream code: 8 increments of 1.25 sample intervals, each a left-point
rectangle-rule angle, covering samples s .. s+10 with the midpoint at s+5. So ours uses
the exposure [t_s, t_{s+10}]. The left-point rule shifts the effective time by about half
an increment (~3 ms) against our trapezoid rule, so an offset grid is included.

RULE, fixed before the first run:

  Cases     N training pairs, evenly spaced (never test).
  Reference U: upstream nine poses, slerp-densified to 2 px/sample (the V1 default).
  Ours      O(sign, t_d): exposure_homographies at the same pose count, identity
            camera_from_imu, zero bias, rate sign in {+1, -1}, and t_d on OFFSETS_MS.
  Output    per variant, the mean floor, the per-case ratio to U (mean, 95 % bootstrap CI),
            and the share of cases where it beats U.
  VERDICT   ALIGNED if the best O's mean ratio CI includes 1 or lies below it; BETTER if
            the whole CI lies below 0.98; else MISALIGNED (conventions still differ).

    uv run --frozen python examples/path_alignment.py --root data/GyroBlur-Synth --limit 40
    uv run --frozen python examples/path_alignment.py --selfcheck
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur

SPACING = 2.0
OFFSETS_MS = (-4.8, -3.6, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6, 4.8)
SIGNS = (1, -1)


def ours(stream_t, stream_w, s, k, shape, count, sign, offset_ms):
    """Our path over [t_s, t_{s+10}] with a timing offset, as a MotionBlur."""
    lo, hi = max(s - 20, 0), min(s + 31, len(stream_t))
    times = torch.tensor((stream_t[lo:hi] - stream_t[s]) * 1e-9, dtype=torch.float64)
    gyro = torch.tensor(sign * stream_w[lo:hi], dtype=torch.float64)
    end = float((stream_t[s + 10] - stream_t[s]) * 1e-9)
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = offset_ms * 1e-3
    homographies, weights = exposure_homographies(
        times, gyro, torch.tensor(k, dtype=torch.float64), 0.0, end,
        samples=count, nuisance=nuisance,
    )  # fmt: skip
    return MotionBlur(homographies.float(), weights.float(), shape)


def floor(op, sharp, blur, mask):
    with torch.no_grad():
        predicted = op.forward(torch.from_numpy(sharp)[None]).numpy()[0]
    return float(np.sqrt(np.mean((predicted - blur)[mask] ** 2)))


def summarize(reference, variants, seed=0):
    reference = np.asarray(reference)
    rng = np.random.default_rng(seed)
    out = {}
    for name, values in variants.items():
        ratio = np.asarray(values) / reference
        draws = [ratio[rng.integers(0, len(ratio), len(ratio))].mean() for _ in range(4000)]
        out[name] = {
            "mean_floor": float(np.mean(values)),
            "ratio_mean": float(ratio.mean()),
            "ratio_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "beats_reference": float((ratio < 1).mean()),
        }
    best = min(out, key=lambda n: out[n]["ratio_mean"])
    ci = out[best]["ratio_ci95"]
    verdict = "BETTER" if ci[1] < 0.98 else "ALIGNED" if ci[0] <= 1 else "MISALIGNED"
    return {"reference_mean_floor": float(reference.mean()), "best": best,
            "verdict": verdict, "variants": out}  # fmt: skip


def run(root, limit, output):
    root = Path(root)
    sharp_dir, blur_dir = root / "train/sharp", root / "train/avg_blur"
    found = sorted(p.stem for p in listing(sharp_dir.glob("*.png")) if (blur_dir / p.name).exists())
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    rgb = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255 @ LUMA  # noqa: E731
    reference, variants = [], {f"O{sg:+d}_{o:+.1f}ms": [] for sg in SIGNS for o in OFFSETS_MS}
    for case in ids:
        sharp, blur = rgb(sharp_dir / f"{case}.png"), rgb(blur_dir / f"{case}.png")
        s = starts[int(case) - 1]
        base = generate(stream_t[s : s + 11], stream_w[s : s + 11], K, sharp.shape).operator(
            spacing=SPACING, intrinsics=K
        )
        count = len(base.weights)
        grid = [(sg, o) for sg in SIGNS for o in OFFSETS_MS]
        built = {
            name: ours(stream_t, stream_w, s, K, sharp.shape, count, sg, o)
            for name, (sg, o) in zip(variants, grid, strict=True)
        }
        # One common support, so every variant is scored on the same pixels.
        mask = base.mask.numpy() & np.logical_and.reduce([b.mask.numpy() for b in built.values()])
        reference.append(floor(base, sharp, blur, mask))
        for name, op in built.items():
            variants[name].append(floor(op, sharp, blur, mask))
        best = min(variants, key=lambda n: variants[n][-1])
        print(f"{case} U {reference[-1]:.5f}  best {best} {variants[best][-1]:.5f}", flush=True)
    report = {"cases": len(ids), "spacing": SPACING, **summarize(reference, variants)}
    report["per_case"] = {"ids": ids, "reference": reference, "variants": variants}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def selfcheck():
    """Constant rates: our +1 path matches upstream poses; the verdicts are reachable."""
    k = np.array([[600.0, 0, 32], [0, 600.0, 24], [0, 0, 1]])
    stream_t = np.arange(60, dtype=np.int64) * 4_757_604
    stream_w = np.tile([0.3, -0.2, 0.1], (60, 1))
    s, shape = 20, (48, 64)
    base = generate(stream_t[s : s + 11], stream_w[s : s + 11], k, shape).operator(
        spacing=SPACING, intrinsics=k
    )
    mine = ours(stream_t, stream_w, s, k, shape, len(base.weights), 1, 0.0)
    gap = float((base.homographies - mine.homographies).abs().max())
    assert gap < 1e-2, f"constant-rate paths disagree by {gap}"  # float32 + slerp
    ref = [1.0] * 30
    assert summarize(ref, {"a": [0.9] * 30})["verdict"] == "BETTER"
    assert summarize(ref, {"a": [1.0] * 30})["verdict"] == "ALIGNED"
    assert summarize(ref, {"a": [1.3] * 30})["verdict"] == "MISALIGNED"
    print(f"selfcheck passed: constant-rate max homography gap {gap:.2e}; verdicts reachable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", default="reports/path-alignment.json")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        run(args.root, args.limit, args.output)
