#!/usr/bin/env python3
"""Protocol 018 §8.1 profiling: seconds per training sample, data time and peak memory.

PROTOCOL: 018 (tag freeze-018), compute stage 1, user go 12 October 2026. No metric is
computed or recorded; no dev image is read. Images: the first IMAGES non-dev S train ids.

  Grid      crop {128, 256} x CG steps {5, 10} x iterations {4, 6, 8}, 6 steps each, the
            first excluded as warm-up; one sample per step (018 batches by accumulation, so
            seconds per sample sets the batch cost).
  Sample    random crop (seed 0); RSBlur noise on the crop (train.py draws); H from the gyro
            corrupted at full strength (016 draw_corruption) with the E3 crop operator (pose
            count from the clean gyro on the full frame); data term on the crop's support
            minus sat_mask; floor3 base, bound 2, AMP on the prior; full-frame MSE loss.
  Context   (log base, 0, 0): timing-equivalent placeholder for the a, b fit (pilot).
  Records   per config: seconds per step (GPU, synchronised), data seconds (CPU), peak
            memory, mean poses, out-of-memory flag.

    python examples/u018_profile.py --root data/GyroBlur-Synth --drunet CKPT --out OUT.json
"""

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from recipe_train import PAD, windows  # noqa: E402

from gyrorestore import recipe, rsblur  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

IMAGES, STEPS, FLOOR, SHAPE = 8, 6, 7.65 / 255, (720, 1280)


def read(root, kind, i):
    with Image.open(root / f"train/{kind}/{i:06d}.png") as image:
        return np.asarray(image.convert("RGB"), np.float32) / 255


def sample(root, i, times, clean, size, rng, mats, device):
    """One training sample: (y, x, op, mask, sigma, poses)."""
    top, left = int(rng.integers(SHAPE[0] - size + 1)), int(rng.integers(SHAPE[1] - size + 1))
    window = (slice(top, top + size), slice(left, left + size))
    sharp, blur, sat = (torch.from_numpy(read(root, k, i)[window].copy())
                        for k in ("sharp", "avg_blur", "sat_mask"))  # fmt: skip
    y = rsblur.synthesize(blur, sat, rsblur.sample(rng), mats)
    seed = torch.Generator().manual_seed(int(rng.integers(1 << 30)))
    draw = recipe.draw_corruption(1, times.shape[0], 1.0, generator=seed)
    measured = recipe.corrupt(times[None], clean[None], draw)[0]
    exposure = slice(PAD, PAD + 11)
    t, g = times[exposure] - times[PAD], measured[exposure]
    k = torch.tensor(K, dtype=torch.float64)
    n = pose_count(t, clean[exposure], k, 0.0, float(t[-1]), SHAPE)
    shifted = k.clone()
    shifted[0, 2] -= left
    shifted[1, 2] -= top
    h, w = exposure_homographies(t, g, shifted, 0.0, float(t[-1]), samples=n)
    op = MotionBlur(h.float().to(device), w.float().to(device), (size, size))
    support = op.mask.cpu().numpy() & ~(sat.numpy().max(-1) > 0)
    sigma = blind_sigma(y.numpy(), support)
    mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
    to = lambda a: a.permute(2, 0, 1).contiguous().to(device)  # noqa: E731
    return to(y), to(sharp), op, mask, sigma, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = sorted(int(p.stem) for p in listing((args.root / "train/sharp").glob("*.png")))
    ids = [i for i in on_disk if i not in dev][:IMAGES]
    times, clean = windows(args.root, ids)
    times = times - times[:, PAD : PAD + 1]
    mats = rsblur.matrices()
    prior = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    rows = []
    for size, cg, iterations in itertools.product((128, 256), (5, 10), (4, 6, 8)):
        rng = np.random.default_rng(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = Unrolled(copy.deepcopy(prior).requires_grad_(True), iterations=iterations,
                         cg_steps=cg, features=3, floor=FLOOR, bound=2.0, amp=True)  # fmt: skip
        model = model.to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), 1e-5)
        row = {"crop": size, "cg": cg, "iterations": iterations, "oom": False}
        step_s, data_s, poses = [], [], []
        try:
            for step in range(STEPS):
                j = step % len(ids)
                start = time.perf_counter()
                y, x, op, mask, sigma, n = sample(args.root, ids[j], times[j], clean[j], size,
                                                  rng, mats, device)  # fmt: skip
                torch.cuda.synchronize()
                ready = time.perf_counter()
                base = max(sigma, FLOOR)
                out, _ = model(y, sigma, op, mask, context=[np.log(base), 0.0, 0.0])
                loss = (out - x).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                if step:
                    step_s.append(time.perf_counter() - ready)
                    data_s.append(ready - start)
                    poses.append(n)
                if not torch.isfinite(loss):
                    row["nonfinite"] = True
        except torch.cuda.OutOfMemoryError:
            row["oom"] = True
        row |= {"seconds_per_step": float(np.mean(step_s)) if step_s else None,
                "data_seconds": float(np.mean(data_s)) if data_s else None,
                "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                "poses": float(np.mean(poses)) if poses else None}  # fmt: skip
        print("ROW", json.dumps(row), flush=True)
        rows.append(row)
        del model, optimizer
    result = {"gpu": torch.cuda.get_device_name(0), "images": ids, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
