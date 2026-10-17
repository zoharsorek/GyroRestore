#!/usr/bin/env python3
"""Can a gyro regime classifier choose a better H? Headroom pilot before any training.

A classification head can only improve the operator by choosing, per exposure, between
H constructions. So measure first, on training pairs, whether the per-case best
construction beats the best single global one, and whether the winner tracks a gyro
regime (angular acceleration within the exposure). No network, checkpoint or
restoration is involved; H quality is the forward floor rms(H x_sharp - y) on H's mask.

RULE, fixed before the first run:

  Cases      N training pairs, evenly spaced across the scene-ordered split (never test).
  Variants   V0 released nine poses (GyroDeblurNet generator, unchanged).
             V1 slerp-densified to SPACING px/sample through those nine poses (piecewise-
                constant angular velocity between poses).
             V2 cubic RotationSpline through the same nine poses at the same pose count
                (continuous angular velocity and acceleration).
  Regime     rms angular acceleration of the 11 raw gyro samples, rad/s^2.
  Headroom   per-case relative reduction of the oracle (per-case best variant) against
             the best single global variant, mean with a 4000-draw paired bootstrap CI.
  Signal     Spearman rho between the regime and log(floor_V2 / floor_V1).
  VERDICT    ADOPT_GLOBAL if one variant is best in >= 90 % of cases (use it everywhere,
             no classifier needed). Else CLASSIFIER_WARRANTED if the headroom CI lower
             bound >= 2 % and |rho| >= 0.3 with p < 0.01. Else NOT_WARRANTED.

    uv run --frozen python examples/regime_headroom.py --root data/GyroBlur-Synth --limit 60
    uv run --frozen python examples/regime_headroom.py --selfcheck
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, RotationSpline
from scipy.stats import spearmanr

from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur

SPACING, ADOPT, MARGIN, RHO = 2.0, 0.90, 0.02, 0.3
VARIANTS = ("V0_nine", "V1_slerp", "V2_spline")


def spline_operator(field, count, k):
    """Same poses and count as V1, but a C2 rotation spline instead of slerp."""
    rotations = np.linalg.inv(k) @ field.point_homographies @ k
    spline = RotationSpline(np.linspace(0, 1, len(rotations)), Rotation.from_matrix(rotations))
    poses = k @ spline(np.linspace(0, 1, count)).as_matrix() @ np.linalg.inv(k)
    weights = torch.ones(count, dtype=torch.float32)
    weights[[0, -1]] = 0.5
    return MotionBlur(
        torch.from_numpy(np.linalg.inv(poses)).float(), weights / weights.sum(), field.shape
    )


def operators(field, k):
    v0 = field.operator()
    v1 = field.operator(spacing=SPACING, intrinsics=k)
    return [v0, v1, spline_operator(field, len(v1.weights), k)]


def floor(operator, sharp, blur):
    with torch.no_grad():
        predicted = operator.forward(torch.from_numpy(sharp)[None]).numpy()[0]
    mask = operator.mask.numpy()
    return float(np.sqrt(np.mean((predicted - blur)[mask] ** 2)))


def regime(times_ns, rates):
    dt = np.diff(times_ns) * 1e-9
    return float(np.sqrt(np.mean(np.sum((np.diff(rates, axis=0) / dt[:, None]) ** 2, axis=1))))


def verdict(floors, regimes, seed=0):
    """floors: cases x variants."""
    floors, regimes = np.asarray(floors), np.asarray(regimes)
    winners = floors.argmin(axis=1)
    shares = np.bincount(winners, minlength=floors.shape[1]) / len(winners)
    global_best = int(floors.mean(axis=0).argmin())
    reduction = 1 - floors.min(axis=1) / floors[:, global_best]
    rng = np.random.default_rng(seed)
    draws = [reduction[rng.integers(0, len(reduction), len(reduction))].mean() for _ in range(4000)]
    ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    rho, p = spearmanr(regimes, np.log(floors[:, 2] / floors[:, 1]))
    if shares.max() >= ADOPT:
        result = f"ADOPT_GLOBAL:{VARIANTS[int(shares.argmax())]}"
    elif ci[0] >= MARGIN and abs(rho) >= RHO and p < 0.01:
        result = "CLASSIFIER_WARRANTED"
    else:
        result = "NOT_WARRANTED"
    return {
        "verdict": result,
        "winner_shares": dict(zip(VARIANTS, shares.tolist(), strict=True)),
        "global_best": VARIANTS[global_best],
        "mean_floor": dict(zip(VARIANTS, floors.mean(axis=0).tolist(), strict=True)),
        "oracle_headroom_mean": float(reduction.mean()),
        "oracle_headroom_ci95": ci,
        "spearman_regime_vs_log_v2_over_v1": [float(rho), float(p)],
    }


def run(root, limit, output):
    root = Path(root)
    sharp_dir, blur_dir = root / "train/sharp", root / "train/avg_blur"
    found = sorted(p.stem for p in listing(sharp_dir.glob("*.png")) if (blur_dir / p.name).exists())
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])
    luminance = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255 @ LUMA  # noqa: E731
    per_case, floors, regimes = [], [], []
    for case in ids:
        sharp, blur = luminance(sharp_dir / f"{case}.png"), luminance(blur_dir / f"{case}.png")
        s = starts[int(case) - 1]
        t, w = times[s : s + 11], rates[s : s + 11]
        field = generate(t, w, K, sharp.shape)
        values = [floor(op, sharp, blur) for op in operators(field, K)]
        floors.append(values)
        regimes.append(regime(t, w))
        per_case.append({"case": case, "regime_rad_s2": regimes[-1], "floors": values})
        print(case, f"{regimes[-1]:8.2f}", " ".join(f"{v:.5f}" for v in values), flush=True)
    report = {
        "cases": len(ids),
        "spacing": SPACING,
        **verdict(floors, regimes),
        "per_case": per_case,
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def selfcheck():
    """V2 equals V1 under constant angular velocity; all three verdicts are reachable."""
    k = np.array([[600.0, 0, 32], [0, 600.0, 24], [0, 0, 1]])
    times = np.arange(11, dtype=np.int64) * 1_000_000
    field = generate(times, np.tile([0.3, -0.2, 0.1], (11, 1)), k, (48, 64))
    v0, v1, v2 = operators(field, k)
    assert np.allclose(v1.homographies, v2.homographies, atol=1e-4), "constant rate must agree"
    rng = np.random.default_rng(1)
    base = rng.uniform(0.01, 0.03, (40, 1))
    regimes = rng.uniform(0, 50, 40)
    assert verdict(base * [1.2, 1.0, 1.1], regimes)["verdict"] == "ADOPT_GLOBAL:V1_slerp"
    tilt = np.where(regimes > 25, 0.8, 1.2)[:, None]
    mixed = base * np.hstack([np.full((40, 1), 2.0), np.ones((40, 1)), tilt])
    assert verdict(mixed, regimes)["verdict"] == "CLASSIFIER_WARRANTED"
    noise = base * np.hstack(
        [np.full((40, 1), 2.0), np.ones((40, 1)), 1 + rng.normal(0, 1e-3, (40, 1))]
    )
    assert verdict(noise, regimes)["verdict"] == "NOT_WARRANTED"
    print("selfcheck passed: constant-rate agreement and all three verdicts reachable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--output", default="reports/regime-headroom.json")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        run(args.root, args.limit, args.output)
