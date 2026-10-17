#!/usr/bin/env python3
"""Zero-shot camera-IMU axis mapping from blurred images and gyro alone.

camera_from_imu has so far been taken as known (identity on GyroBlur-Synth) or found by
a separate registration analysis (the drone). Here it is chosen BLIND: for each of the 24
proper signed axis permutations and both rate signs, build H from the gyro, restore the
blurred image with a fixed gradient-Tikhonov prior, and score how well a smooth image
explains the observation under that H. No sharp image, released field or dataset
convention is used. GyroBlur-Synth's known answer (identity, sign +1) validates it.

RULE, fixed before the first run (training pairs only):

  Input     blurred luma, 4x average-pooled (K rescaled), with sat_mask regions excluded.
  Per candidate  N from geometry.pose_count; x_hat = argmin 1/2||Hx-y||^2_M + LAMBDA/2
            ||grad x||^2, via CG (STEPS). Criteria on the support common to all candidates:
            J (primary) = the minimized objective per pixel;
            S (secondary) = normalized gradient sparsity ||grad x_hat||_1 / ||grad x_hat||_2.
  Pooled    the sum over frames of log J; the lowest wins.
  VERDICT   ZERO_SHOT_OK if the pooled J winner is (identity, +1) AND the per-frame J
            winner is (identity, +1) in >= 70 % of frames AND the pooled log-J margin to
            the runner-up exceeds 0; else report the confusions (expected: roll-sign or
            rate-sign twins).

    uv run --frozen python examples/blind_axes.py --root data/GyroBlur-Synth --limit 20
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gyrorestore.baselines import gradient, gradient_adjoint
from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur
from gyrorestore.solver import conjugate_gradient

POOL, LAMBDA, STEPS = 4, 1e-2, 60


def candidates():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                out.extend([(m, 1), (m, -1)])
    return out


def restore(op, y, mask):
    def normal(x):
        return op.adjoint(op.forward(x) * mask) + LAMBDA * gradient_adjoint(gradient(x))

    return conjugate_gradient(normal, op.adjoint(y * mask), initial=y, steps=STEPS).image


def run(root, limit, output):
    root = Path(root)
    sharp_dir, blur_dir, sat_dir = (root / f"train/{d}" for d in ("sharp", "avg_blur", "sat_mask"))
    found = sorted(p.stem for p in listing(blur_dir.glob("*.png")))
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    k = torch.tensor(K, dtype=torch.float64)
    k_low = k.clone()
    k_low[:2, :2] /= POOL
    k_low[:2, 2] = (k[:2, 2] + 0.5) / POOL - 0.5
    cands = candidates()
    truth = next(i for i, (m, s) in enumerate(cands) if np.array_equal(m, np.eye(3)) and s == 1)
    log_j = np.zeros((len(ids), len(cands)))
    sparsity = np.zeros_like(log_j)
    for f, case in enumerate(ids):
        rgb = np.array(Image.open(blur_dir / f"{case}.png").convert("RGB"), np.float32) / 255
        sat = np.asarray(Image.open(sat_dir / f"{case}.png")).max(axis=-1) > 0
        y = F.avg_pool2d(torch.from_numpy(rgb @ LUMA)[None, None], POOL)[0]
        keep = F.max_pool2d(torch.from_numpy(sat.astype(np.float32))[None, None], POOL)[0, 0] == 0
        shape = tuple(y.shape[-2:])
        s = starts[int(case) - 1]
        times = torch.tensor((stream_t[s : s + 11] - stream_t[s]) * 1e-9, dtype=torch.float64)
        base = torch.tensor(stream_w[s : s + 11], dtype=torch.float64)
        ops = []
        for m, sign in cands:
            gyro = sign * base @ torch.tensor(m, dtype=torch.float64).T
            n = pose_count(times, gyro, k_low, 0.0, float(times[-1]), shape)
            h, w = exposure_homographies(times, gyro, k_low, 0.0, float(times[-1]), samples=n)
            ops.append(MotionBlur(h.float(), w.float(), shape))
        mask = (torch.stack([o.mask for o in ops]).all(0) & keep)[None].float()
        for c, op in enumerate(ops):
            x = restore(op, y, mask)
            r = (op.forward(x) - y) * mask
            g = gradient(x)
            objective = 0.5 * r.square().sum() + 0.5 * LAMBDA * g.square().sum()
            log_j[f, c] = float(torch.log(objective / mask.sum()))
            sparsity[f, c] = float(g.abs().sum() / g.square().sum().sqrt())
        print(case, "winner", int(log_j[f].argmin()), "truth", truth,
              f"margin {np.sort(log_j[f])[1] - log_j[f].min():.4f}", flush=True)  # fmt: skip
    pooled = log_j.sum(0)
    order = np.argsort(pooled)
    per_frame = log_j.argmin(1)
    accuracy = float((per_frame == truth).mean())
    ok = order[0] == truth and accuracy >= 0.7 and pooled[order[1]] - pooled[order[0]] > 0
    describe = lambda i: {"camera_from_imu": cands[i][0].tolist(), "rate_sign": cands[i][1]}  # noqa: E731
    report = {
        "frames": len(ids), "lambda": LAMBDA, "pool": POOL,
        "verdict": "ZERO_SHOT_OK" if ok else "CONFUSED",
        "truth_index": truth, "pooled_winner": describe(int(order[0])),
        "pooled_top5": [dict(describe(int(i)), pooled_log_j=float(pooled[i])) for i in order[:5]],
        "per_frame_accuracy_J": accuracy,
        "per_frame_accuracy_S": float((sparsity.argmin(1) == truth).mean()),
        "pooled_margin": float(pooled[order[1]] - pooled[order[0]]),
        "per_frame_winners": [describe(int(i)) for i in per_frame],
    }  # fmt: skip
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output", default="reports/blind-axes.json")
    args = parser.parse_args()
    run(args.root, args.limit, args.output)
