#!/usr/bin/env python3
# ruff: noqa: B023  (every lambda is called immediately inside timed())
"""Protocol 018 Amendment 3 (c): where the pilot's time goes. Timing only; no metric is computed.

The smoke at b820146 measured 1.47 s per training sample (profiling: 0.35) and 10.5 s of model
time per full-frame dev case. This times the parts on the first CASES S0(a) dev cases and on
SAMPLES training samples (one worker, no DataLoader):

  dev     operator build + cache, one forward and one adjoint apply, one DRUNet call (AMP),
          one CG solve (10 steps), the full 8-iteration model forward
  train   reads, full-frame synthesis, clean-gyro full-frame mask, blind sigma, the a, b fit,
          the corrupted crop operator

    python examples/u018_speed.py --root data/GyroBlur-Synth --drunet CKPT --out OUT.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from recipe_train import PAD, windows  # noqa: E402
from u018_pilot import FLOOR, K64, S0A_ROWS, SHAPE, dev_case, noise_context  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402

CASES, SAMPLES = 4, 6


def timed(fn, sync=True):
    if sync:
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if sync:
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    root = args.root
    s0a = [json.loads(x)["id"] for x in Path(S0A_ROWS).read_text().splitlines()][:CASES]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream = (
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )
    mats = rsblur.matrices()
    prior = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    model = Unrolled(prior, iterations=8, cg_steps=10, features=3, floor=FLOOR, bound=2.0, amp=True)
    model = model.to(device).eval()
    result = {"gpu": torch.cuda.get_device_name(0), "cpus": os.cpu_count(), "dev": [], "train": []}

    with torch.no_grad():
        for case in s0a:
            (observed, _, light, h, w), prep = timed(
                lambda c=case: dev_case(root, c, starts, stream, mats), sync=False
            )
            row = {"id": case, "poses": len(h), "prep": prep}
            op, row["op_build"] = timed(
                lambda: MotionBlur(
                    h.float().to(device), w.float().to(device), SHAPE, cache_entries=1_500_000_000
                )
            )
            y = observed.permute(2, 0, 1).float().contiguous().to(device)
            _, row["first_forward"] = timed(lambda: op.forward(y))
            _, row["forward"] = timed(lambda: op.forward(y))
            _, row["adjoint"] = timed(lambda: op.adjoint(y))
            _, row["drunet"] = timed(lambda: model.denoise(y, torch.tensor(0.05, device=device)))
            support = op.mask.cpu().numpy() & ~light
            sigma = blind_sigma(observed.numpy(), support)
            context, _, _ = noise_context(observed.numpy(), max(sigma, FLOOR))
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            _, row["model"] = timed(lambda: model(y, sigma, op, mask, context=context))
            row["cached"] = op._cache is not None
            print("DEV", json.dumps(row), flush=True)
            result["dev"].append(row)

    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    ids = [
        i
        for i in sorted(
            int(p.stem) for p in listing((root / "train/sharp").glob("*.png")) if p.stem.isdigit()
        )
        if i not in dev
    ][:SAMPLES]
    times, clean = windows(root, ids)
    for j, i in enumerate(ids):
        row, rng = {"id": i}, np.random.default_rng(j)

        def read(kind, i=i):
            with Image.open(root / f"train/{kind}/{i:06d}.png") as image:
                return torch.from_numpy(np.asarray(image.convert("RGB"), np.float32) / 255)

        (blur, sat), row["read"] = timed(lambda: (read("avg_blur"), read("sat_mask")), sync=False)
        full, row["synth"] = timed(
            lambda: rsblur.synthesize(
                blur, sat, rsblur.sample(rng), mats, torch.Generator().manual_seed(j)
            ),
            sync=False,
        )
        t, g = times[j][PAD : PAD + 11], clean[j][PAD : PAD + 11]
        n = pose_count(t, g, K64, 0.0, float(t[-1]), SHAPE)
        (hc, wc), row["homographies"] = timed(
            lambda: exposure_homographies(t, g, K64, 0.0, float(t[-1]), samples=n), sync=False
        )
        valid, row["full_mask"] = timed(
            lambda: MotionBlur(hc.float(), wc.float(), SHAPE).mask.numpy(), sync=False
        )
        support = valid & ~(sat.numpy().max(-1) > 0)
        sigma, row["blind_sigma"] = timed(lambda: blind_sigma(full.numpy(), support), sync=False)
        _, row["context"] = timed(
            lambda: noise_context(full.numpy(), max(sigma, FLOOR)), sync=False
        )
        _, row["crop_op"] = timed(
            lambda: MotionBlur(hc.float(), wc.float(), (128, 128)).mask, sync=False
        )
        row["poses"] = n
        print("TRAIN", json.dumps(row), flush=True)
        result["train"].append(row)
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
