#!/usr/bin/env python3
"""Attribute the path-alignment gain and test two unmodelled terms in the forward model.

Follows path_alignment.py (ours beat upstream by 26% on the forward floor). Three
questions, all on training pairs, all at the pre-specified point: rate sign +1, t_d = 0.

  Context   does the gain come from integration, or from gyro samples outside s..s+10?
            O_ctx uses stream[s-20 : s+31]; O_win uses exactly s..s+10, as upstream does.
  Gamma     was the blur averaged in linear light? LIN applies H to the inverse-sRGB
            linearised sharp image and re-encodes before comparing. The floor is always
            measured in sRGB, so every row is on the same scale.
  Saturation  pixels with any nonzero sat_mask value are excluded from the common support
            in every row (the dataset ships the mask; earlier floors ignored it).

RULE, fixed before the first run:

  Rows      U (upstream, 2 px densified), O_win, O_ctx, each in SRGB and LIN.
  Ratios    per case, with a 4000-draw bootstrap 95 % CI on the mean:
            integration  O_win_SRGB / U_SRGB
            context      O_ctx_SRGB / O_win_SRGB
            gamma        O_ctx_LIN  / O_ctx_SRGB
  VERDICT   per ratio: HELPS if the CI lies wholly below 0.98, HURTS if wholly above 1.02,
            else NEUTRAL.

    uv run --frozen python examples/forward_ablation.py --root data/GyroBlur-Synth --limit 40
    uv run --frozen python examples/forward_ablation.py --selfcheck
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
ROWS = ("U", "O_win", "O_ctx")
RATIOS = {
    "integration": (("O_win", "SRGB"), ("U", "SRGB")),
    "context": (("O_ctx", "SRGB"), ("O_win", "SRGB")),
    "gamma": (("O_ctx", "LIN"), ("O_ctx", "SRGB")),
}


def to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def ours(stream_t, stream_w, s, k, shape, count, *, context):
    lo, hi = (max(s - 20, 0), min(s + 31, len(stream_t))) if context else (s, s + 11)
    times = torch.tensor((stream_t[lo:hi] - stream_t[s]) * 1e-9, dtype=torch.float64)
    gyro = torch.tensor(stream_w[lo:hi], dtype=torch.float64)
    end = float((stream_t[s + 10] - stream_t[s]) * 1e-9)
    homographies, weights = exposure_homographies(
        times, gyro, torch.tensor(k, dtype=torch.float64), 0.0, end, samples=count
    )
    return MotionBlur(homographies.float(), weights.float(), shape)


def apply(op, image):
    with torch.no_grad():
        return op.forward(torch.from_numpy(image.astype(np.float32))[None]).numpy()[0]


def blurred(op, rgb, space):
    """RGB in [0, 1] -> blurred luma, averaged in sRGB or in linear light."""
    if space == "SRGB":
        return np.stack([apply(op, rgb[..., c]) for c in range(3)], -1) @ LUMA
    lin = np.stack([apply(op, to_linear(rgb[..., c])) for c in range(3)], -1)
    return to_srgb(lin) @ LUMA


def verdict(ratios, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, values in ratios.items():
        v = np.asarray(values)
        draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]
        ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        call = "HELPS" if ci[1] < 0.98 else "HURTS" if ci[0] > 1.02 else "NEUTRAL"
        out[name] = {"mean": float(v.mean()), "ci95": ci, "verdict": call}
    return out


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
    floors = {f"{r}_{sp}": [] for r in ROWS for sp in ("SRGB", "LIN")}
    ratios = {name: [] for name in RATIOS}
    sat_share = []
    for case in ids:
        sharp, blur_rgb = read(sharp_dir / f"{case}.png"), read(blur_dir / f"{case}.png")
        blur = blur_rgb @ LUMA
        s = starts[int(case) - 1]
        shape = blur.shape
        base = generate(stream_t[s : s + 11], stream_w[s : s + 11], K, shape).operator(
            spacing=SPACING, intrinsics=K
        )
        count = len(base.weights)
        ops = {
            "U": base,
            "O_win": ours(stream_t, stream_w, s, K, shape, count, context=False),
            "O_ctx": ours(stream_t, stream_w, s, K, shape, count, context=True),
        }
        saturated = np.asarray(Image.open(sat_dir / f"{case}.png")).max(axis=-1) > 0
        mask = np.logical_and.reduce([o.mask.numpy() for o in ops.values()]) & ~saturated
        sat_share.append(float(saturated.mean()))
        case_floor = {}
        for r, op in ops.items():
            for sp in ("SRGB", "LIN"):
                pred = blurred(op, sharp, sp)
                case_floor[f"{r}_{sp}"] = float(np.sqrt(np.mean((pred - blur)[mask] ** 2)))
                floors[f"{r}_{sp}"].append(case_floor[f"{r}_{sp}"])
        for name, (a, b) in RATIOS.items():
            ratios[name].append(case_floor[f"{a[0]}_{a[1]}"] / case_floor[f"{b[0]}_{b[1]}"])
        print(case, " ".join(f"{k} {v:.5f}" for k, v in case_floor.items()), flush=True)
    report = {
        "cases": len(ids),
        "saturated_share_mean": float(np.mean(sat_share)),
        "mean_floor": {k: float(np.mean(v)) for k, v in floors.items()},
        "ratios": verdict(ratios),
        "per_case": {"ids": ids, "floors": floors, "ratios": ratios},
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def selfcheck():
    """sRGB round trip is exact; averaging in linear light differs from sRGB at edges."""
    v = np.linspace(0, 1, 101)
    assert np.allclose(to_srgb(to_linear(v)), v, atol=1e-6)
    edge = np.array([0.1, 0.9])
    srgb_mean, lin_mean = edge.mean(), to_srgb(to_linear(edge).mean())
    assert lin_mean > srgb_mean + 0.05, (srgb_mean, lin_mean)  # linear averaging is brighter
    assert verdict({"a": [0.9] * 30})["a"]["verdict"] == "HELPS"
    assert verdict({"a": [1.0] * 30})["a"]["verdict"] == "NEUTRAL"
    assert verdict({"a": [1.1] * 30})["a"]["verdict"] == "HURTS"
    print("selfcheck passed: sRGB round trip, linear-vs-sRGB averaging differ, verdicts reachable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", default="reports/forward-ablation.json")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        run(args.root, args.limit, args.output)
