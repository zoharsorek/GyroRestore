#!/usr/bin/env python3
"""Error budget for H: which physical error source costs the forward model most?

Decides which auxiliary task could improve H generation, before building one. On
GyroBlur-Synth training pairs, each error source is injected into our operator at the
real rig's measured or plausible size, and the forward floor rms(H x_sharp - y) is
compared with the clean operator on the same case. The synthetic blur was made from the
clean gyro, so any increase is the cost of that error in H. No restoration, no network.

RULE, fixed before the first run:

  Cases     N training pairs, evenly spaced across the scene-ordered split (never test).
  Base H    V1: the released nine poses, slerp-densified to 2 px/sample (regime pilot winner).
  Sources   (rig magnitudes from 120113 and the acquisition notes)
            noise      white gyro noise, ARW 0.0112 deg/s/sqrt(Hz) per axis (quietest
                       120113 window; an upper bound), mean of 5 draws
            bias       (0.0065, -0.0075, 0.0088) rad/s, the measured 120113 bias
            timing_1/2/5  gyro evaluated 1, 2, 5 ms late (stream interpolation)
            extrinsic  1 degree camera-IMU rotation about (1,1,1)/sqrt(3)
            focal      focal length +1 %
            principal  principal point +10 px in x and y
            transl_5/15   a linear image translation smear of 5 / 15 px over the exposure
                       (rig: f v T / Z = 3-38 px at 190 ms), along x
  Metric    per case, relative floor increase floor_err / floor_clean - 1; mean with a
            4000-draw paired bootstrap 95 % CI. Also the operator change
            rms(H_err x - H_clean x) / rms(y), which does not depend on dataset residuals.
  VERDICT   a source is a TASK_CANDIDATE if its CI lower bound exceeds 1 %; candidates are
            ranked by mean. Below that it is NEGLIGIBLE at these magnitudes.
  Caveat    synthetic exposures span ~48 ms, a quarter of the rig's 190 ms, and motion
            differs. Rotation-driven costs on the rig are larger; the ranking, not the
            absolute size, is the output.

    uv run --frozen python examples/error_budget.py --root data/GyroBlur-Synth --limit 40
    uv run --frozen python examples/error_budget.py --selfcheck
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.motion_field import generate, resample
from gyrorestore.operator import MotionBlur

SPACING, MARGIN, DRAWS = 2.0, 0.01, 5
ARW = np.radians(0.0112)  # rad/s/sqrt(Hz)
BIAS = np.array([0.0065, -0.0075, 0.0088])
EXTRINSIC = Rotation.from_rotvec(np.radians(1.0) * np.ones(3) / np.sqrt(3)).as_matrix()
SOURCES = (
    "noise", "bias", "timing_1", "timing_2", "timing_5",
    "extrinsic", "focal", "principal", "transl_5", "transl_15",
)  # fmt: skip


def operator(points, count, k, shape, smear=0.0):
    """V1 construction; an optional linear x-translation smear is composed per pose."""
    poses = resample(points, count, k)
    if smear:
        for i, tau in enumerate(np.linspace(-0.5, 0.5, count)):
            poses[i] = np.array([[1, 0, smear * tau], [0, 1, 0], [0, 0, 1.0]]) @ poses[i]
    weights = torch.ones(count, dtype=torch.float32)
    weights[[0, -1]] = 0.5
    return MotionBlur(
        torch.from_numpy(np.linalg.inv(poses)).float(), weights / weights.sum(), shape
    )


def forward(op, image):
    with torch.no_grad():
        return op.forward(torch.from_numpy(image)[None]).numpy()[0]


def variants(stream_t, stream_w, s, k, shape, rng):
    """Yield (source, list of (points, k_used, smear)) for one case."""
    t, w = stream_t[s : s + 11], stream_w[s : s + 11]
    late = lambda ms: np.stack(  # noqa: E731
        [np.interp(t + int(ms * 1e6), stream_t, stream_w[:, i]) for i in range(3)], 1
    )
    dt = np.median(np.diff(t)) * 1e-9
    kf, kp = k.copy(), k.copy()
    kf[0, 0] *= 1.01
    kf[1, 1] *= 1.01
    kp[:2, 2] += 10
    rates = {
        "noise": [w + rng.normal(0, ARW / np.sqrt(dt), w.shape) for _ in range(DRAWS)],
        "bias": [w + BIAS],
        "timing_1": [late(1)],
        "timing_2": [late(2)],
        "timing_5": [late(5)],
        "extrinsic": [w @ EXTRINSIC.T],
    }
    for name, draws in rates.items():
        yield name, [(generate(t, r, k, shape).point_homographies, k, 0.0) for r in draws]
    clean = generate(t, w, k, shape).point_homographies
    yield "focal", [(generate(t, w, kf, shape).point_homographies, kf, 0.0)]
    yield "principal", [(generate(t, w, kp, shape).point_homographies, kp, 0.0)]
    yield "transl_5", [(clean, k, 5.0)]
    yield "transl_15", [(clean, k, 15.0)]


def summarize(increase, change, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name in SOURCES:
        values = np.array(increase[name])
        draws = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(4000)]
        ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        out[name] = {
            "floor_increase_mean": float(values.mean()),
            "floor_increase_ci95": ci,
            "operator_change_mean": float(np.mean(change[name])),
            "verdict": "TASK_CANDIDATE" if ci[0] > MARGIN else "NEGLIGIBLE",
        }
    ranking = sorted(out, key=lambda n: -out[n]["floor_increase_mean"])
    return {"by_source": out, "ranking": ranking}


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
    rng = np.random.default_rng(2026)
    increase = {n: [] for n in SOURCES}
    change = {n: [] for n in SOURCES}
    for case in ids:
        sharp, blur = rgb(sharp_dir / f"{case}.png"), rgb(blur_dir / f"{case}.png")
        s = starts[int(case) - 1]
        field = generate(stream_t[s : s + 11], stream_w[s : s + 11], K, sharp.shape)
        base = field.operator(spacing=SPACING, intrinsics=K)
        count, mask = len(base.weights), base.mask.numpy()
        clean_pred = forward(base, sharp)
        clean = np.sqrt(np.mean((clean_pred - blur)[mask] ** 2))
        scale = np.sqrt(np.mean(blur[mask] ** 2))
        line = f"{case} clean {clean:.5f}"
        for name, draws in variants(stream_t, stream_w, s, K, sharp.shape, rng):
            inc, chg = [], []
            for points, k_used, smear in draws:
                # Poses are built with the erroneous calibration but applied on the true grid.
                pred = forward(operator(points, count, k_used, sharp.shape, smear), sharp)
                inc.append(np.sqrt(np.mean((pred - blur)[mask] ** 2)) / clean - 1)
                chg.append(np.sqrt(np.mean((pred - clean_pred)[mask] ** 2)) / scale)
            increase[name].append(float(np.mean(inc)))
            change[name].append(float(np.mean(chg)))
            line += f" {name} {increase[name][-1]:+.4f}"
        print(line, flush=True)
    report = {"cases": len(ids), "spacing": SPACING, **summarize(increase, change)}
    report["per_case"] = {"ids": ids, "increase": increase, "change": change}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def selfcheck():
    """Zero error reproduces the clean operator; the verdict threshold is reachable both ways."""
    k = np.array([[600.0, 0, 32], [0, 600.0, 24], [0, 0, 1]])
    times = np.arange(11, dtype=np.int64) * 5_000_000
    rates = np.tile([0.3, -0.2, 0.1], (11, 1))
    field = generate(times, rates, k, (48, 64))
    base = field.operator(spacing=SPACING, intrinsics=k)
    rebuilt = operator(field.point_homographies, len(base.weights), k, (48, 64))
    assert torch.allclose(base.homographies, rebuilt.homographies, atol=1e-5)
    smeared = operator(field.point_homographies, len(base.weights), k, (48, 64), smear=5.0)
    assert not torch.allclose(base.homographies, smeared.homographies, atol=1e-3)
    big = {n: [0.05] * 20 for n in SOURCES}
    small = {n: [0.001] * 20 for n in SOURCES}
    assert summarize(big, big)["by_source"]["bias"]["verdict"] == "TASK_CANDIDATE"
    assert summarize(small, small)["by_source"]["bias"]["verdict"] == "NEGLIGIBLE"
    print("selfcheck passed: clean rebuild matches V1, smear changes H, both verdicts reachable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", default="reports/error-budget.json")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        run(args.root, args.limit, args.output)
