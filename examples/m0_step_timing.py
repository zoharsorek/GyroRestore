#!/usr/bin/env python3
"""Rapid smoke: time M0 optimizer steps on one 256 x 256 crop of NON-dev train image 1.

No metric is recorded; only seconds per step and the parameter count. Image 1 is outside
the S dev split (reports/s-dev-split.json). The crop operator follows 002 Amendment 2
part 4, E3 (shifted principal point, mask recomputed in the crop, pose count on the full
image). The first step is excluded as warm-up.

    uv run --frozen python examples/m0_step_timing.py --root data/GyroBlur-Synth \\
        --drunet /path/to/drunet_color.pth --device cuda
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import rsblur
from gyrorestore.benchmark import K
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma
from gyrorestore.unrolled import Unrolled

CASE, TOP, LEFT, SIZE, STEPS = 1, 232, 512, 256, 4


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    dev_ids = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    assert CASE not in dev_ids, "the timing image must be outside the dev split"
    device = torch.device(args.device)
    starts = [int(x) for x in (args.root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    t_ns = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])

    def read(d):
        path = args.root / f"train/{d}/{CASE:06d}.png"
        return np.array(Image.open(path).convert("RGB"), np.float32) / 255

    sharp, clean, sat = read("sharp"), read("avg_blur"), read("sat_mask")
    observed = rsblur.synthesize(
        torch.from_numpy(clean), torch.from_numpy(sat),
        rsblur.sample(np.random.default_rng(CASE)), rsblur.matrices(),
        torch.Generator().manual_seed(CASE),
    )  # fmt: skip
    s = starts[CASE - 1]
    t = torch.tensor((t_ns[s : s + 11] - t_ns[s]) * 1e-9, dtype=torch.float64)
    g, k = torch.tensor(rates[s : s + 11]), torch.tensor(K, dtype=torch.float64)
    n = pose_count(t, g, k, 0.0, float(t[-1]), clean.shape[:2])
    shifted = k.clone()
    shifted[0, 2] -= LEFT
    shifted[1, 2] -= TOP
    h, w = exposure_homographies(t, g, shifted, 0.0, float(t[-1]), samples=n)
    op = MotionBlur(h.float().to(device), w.float().to(device), (SIZE, SIZE))
    window = (slice(TOP, TOP + SIZE), slice(LEFT, LEFT + SIZE))
    y = observed[window].permute(2, 0, 1).contiguous().to(device)
    x = torch.from_numpy(sharp[window]).permute(2, 0, 1).contiguous().to(device)
    support = op.mask.cpu().numpy() & ~(sat[window].max(-1) > 0)
    mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
    sigma = blind_sigma(observed[window].numpy(), support)
    prior = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    model = Unrolled(prior.requires_grad_(True)).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-5)
    times = []
    for _ in range(STEPS):
        start = time.perf_counter()
        out, _ = model(y, sigma, op, mask)
        loss = (out - x).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        synchronize(device)
        times.append(time.perf_counter() - start)
    print(json.dumps({
        "device": str(device), "poses": n, "crop": SIZE,
        "seconds_per_step_after_warmup": float(np.mean(times[1:])),
        "parameters": sum(p.numel() for p in model.parameters()),
    }))  # fmt: skip


if __name__ == "__main__":
    main()
