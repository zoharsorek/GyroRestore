#!/usr/bin/env python3
"""002 A2's overdue V1 calibration: axes and fixed offset by the forward floor, then frozen.

PROTOCOL (committed before any floor is computed; auditor's design after the V1
like-for-like read ours 4.6 dB BELOW the blurry input):

  Frames    the 43 reserved V1 train videos (reports/v1-train-subset.json, on the SSD);
            20 videos by random.Random("v1-a2-cal").sample, one scored frame each
            (sorted blur frames minus first/last 2) by random.Random(f"v1-a2-cal:{video}").
  Floor     linear domain (stored ** 2.2), HALF resolution (2 x 2 mean; K scaled), fixed
            central mask (64 px margin at half resolution, so every candidate is scored
            on the same pixels): mean over mask and channels of (H x_gt - y)^2. Pose
            count per frame from the placeholder calibration, held for all candidates.
  Arms      identity (no blur), the release placeholder diag(1, -1, -1) at t_d = 0, all
            24 proper signed-permutation camera_from_imu at t_d = 0, then for the 3 best
            axes a t_d grid -20..+20 ms, 1 ms.
  Reading   pooled floor ratio vs identity (sum of floors / sum of identity floors).
  Decision  the A2 V1 calibration = argmin pooled floor over (axes, t_d), frozen. The
            report states whether it equals the placeholder. (A global rate-sign flip is
            improper, det -1, so it is outside the 24 candidates by construction.)
  Confirm   identity, placeholder and the chosen calibration at FULL resolution.
  Also      radiometry on the same frames: blind sigma in the linear and the stored
            (encoded) domain, median luminance.
  Never     restores anything; no V1 val/test or 016 frame is read.

    uv run --frozen python examples/v1_calibration_fit.py --root SSD_SUBSET_DIR
"""

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gyrorestore.benchmark import V1_CAMERA_FROM_IMU, V1_K, read_gyrodvd_frame
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma

MARGIN, GRID_MS, TOP = 64, range(-20, 21), 3


def rotations():
    """The 24 proper signed permutation matrices."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                m[row, col] = sign
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


class Frame:
    def __init__(self, folder, index, scale, device):
        data = read_gyrodvd_frame(folder, index)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]  # noqa: E731
        y, x = to(data["blur"]), to(data["sharp"])
        if scale == 2:
            y, x = F.avg_pool2d(y, 2), F.avg_pool2d(x, 2)
        self.y, self.x = y[0].to(device), x[0].to(device)
        self.shape = tuple(self.y.shape[-2:])
        k = V1_K.copy()
        k[:2, :2] /= scale
        k[:2, 2] = (V1_K[:2, 2] + 0.5) / scale - 0.5
        self.k = torch.tensor(k, dtype=torch.float64)
        self.times = torch.tensor(data["times"], dtype=torch.float64)
        self.rates = torch.tensor(data["rates"], dtype=torch.float64)
        self.start, self.end, self.device = data["start"], data["end"], device
        mask = torch.zeros(self.shape, dtype=torch.bool)
        margin = MARGIN * 2 // scale
        mask[margin:-margin, margin:-margin] = True
        self.mask = mask.to(device)
        place = torch.tensor(V1_CAMERA_FROM_IMU, dtype=torch.float64)
        self.poses = pose_count(self.times, self.rates, self.k, self.start, self.end,
                                self.shape, camera_from_imu=place)  # fmt: skip
        self.data = data

    def floor(self, axes=None, t_d=0.0):
        if axes is None:  # identity: no blur model
            prediction = self.x
        else:
            nuisance = torch.zeros(7, dtype=torch.float64)
            nuisance[0] = t_d
            h, w = exposure_homographies(
                self.times, self.rates, self.k, self.start, self.end, samples=self.poses,
                camera_from_imu=torch.tensor(axes, dtype=torch.float64), nuisance=nuisance,
            )  # fmt: skip
            op = MotionBlur(h.float().to(self.device), w.float().to(self.device), self.shape,
                            mask=self.mask)  # fmt: skip
            prediction = op.forward(self.x)
        return float(((prediction - self.y).square() * self.mask).sum() / (3 * self.mask.sum()))


def pooled(frames, **kw):
    return sum(f.floor(**kw) for f in frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("reports/v1-a2-calibration.json"))
    args = parser.parse_args()
    began = time.perf_counter()
    videos = json.loads(Path("reports/v1-train-subset.json").read_text())["excluded_from_training"]
    chosen = sorted(random.Random("v1-a2-cal").sample(videos, 20))
    picks = []
    for video in chosen:
        folder = args.root / "GyroVD_Syn_train" / video
        indices = sorted(
            int(p.name[:6]) for p in listing((folder / "blur").glob("[0-9]*_blur.png"))
        )
        picks.append((video, folder, random.Random(f"v1-a2-cal:{video}").choice(indices[2:-2])))
    frames = [Frame(folder, i, 2, args.device) for _, folder, i in picks]
    identity = pooled(frames)
    place = V1_CAMERA_FROM_IMU
    axes = {str(m.astype(int).tolist()): m for m in rotations()}
    at_zero = {key: pooled(frames, axes=m) / identity for key, m in axes.items()}
    best = sorted(at_zero, key=at_zero.get)[:TOP]
    grid = {key: {ms: pooled(frames, axes=axes[key], t_d=ms * 1e-3) / identity for ms in GRID_MS}
            for key in best}  # fmt: skip
    key, ms = min(((k, m) for k in best for m in GRID_MS), key=lambda km: grid[km[0]][km[1]])
    chosen_axes, t_d = axes[key], ms * 1e-3
    full = [Frame(folder, i, 1, args.device) for _, folder, i in picks]
    full_identity = pooled(full)
    radiometry = []
    for f in full:
        luminance = f.data["blur"] @ np.array([0.2126, 0.7152, 0.0722])
        everywhere = np.ones(f.shape, dtype=bool)
        radiometry.append({
            "sigma_linear": blind_sigma(f.data["blur"], everywhere),
            "sigma_encoded": blind_sigma(f.data["blur"] ** (1 / 2.2), everywhere),
            "median_luminance_linear": float(np.median(luminance)),
        })  # fmt: skip
    report = {
        "frames": [
            {"video": v, "index": i, "poses": f.poses}
            for (v, _, i), f in zip(picks, frames, strict=True)
        ],
        "half_resolution": {
            "placeholder_ratio": pooled(frames, axes=place) / identity,
            "axes_at_t0_ratio": at_zero,
            "t_d_grid_ratio": grid,
        },
        "decision": {
            "axes": chosen_axes.astype(int).tolist(),
            "t_d_ms": ms,
            "ratio": grid[key][ms],
            "equals_placeholder": bool(np.allclose(chosen_axes, place)),
        },  # fmt: skip
        "full_resolution_ratio": {
            "placeholder": pooled(full, axes=place) / full_identity,
            "chosen": pooled(full, axes=chosen_axes, t_d=t_d) / full_identity,
        },
        "radiometry": radiometry,
        "seconds": time.perf_counter() - began,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("decision", "full_resolution_ratio", "seconds")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
