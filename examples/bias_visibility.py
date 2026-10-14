#!/usr/bin/env python3
"""019 §8a: is a V1-sized gyro bias visible on S? (local pre-check before RecipeNet option A)

PROTOCOL (019 §8a; committed before any output):

  Cases     the first 5 S dev cases (dev_ids[:5]); true H = clean-gyro H (nuisance 0, w 0).
  Bias      per case a seeded sign pattern s in {-1, +1}^3 (default_rng(case)); b = k * s * SD
            for k in {-1, -2, +1, +2}, SD = the per-axis SD of b over the 20 019 §7 oracle fits
            (reports/v1-transfer-ceiling/ceiling.rows.jsonl).
  Restore   the 018 model, untrained (frozen DRUNet, 8 iterations, CG 10, floor3), full support,
            under the true H and under each biased H (biased H's own operator; support fixed at
            the truth, as 015 A4). PSNR on S (gyroblur_metrics) against the sharp image.
  Reading   loss(k) = PSNR(true H) - PSNR(biased H), mean over cases and both signs of |k|.
            VISIBLE iff the mean loss at |k| = 1 is >= 0.3 dB; otherwise option A (S with
            simulated bias) is redesigned or skipped for option B.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from blind_fit import inner_model, restore_inner, s_scene  # noqa: E402

from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402

LEVELS = (-2, -1, 1, 2)
THRESHOLD_DB = 0.3
ROWS = Path("reports/v1-transfer-ceiling/ceiling.rows.jsonl")


def bias_sd():
    fits = [json.loads(x)["fit"]["nuisance"][1:4] for x in ROWS.read_text().splitlines() if x]
    return np.std(np.array(fits), axis=0)


def bias(case, k, sd):
    signs = np.random.default_rng(case).choice([-1.0, 1.0], 3)
    n = torch.zeros(7, dtype=torch.float64)
    n[1:4] = torch.from_numpy(k * signs * sd)
    return n


def reading(rows):
    loss = {a: float(np.mean([r["loss"][str(k)] for r in rows for k in (-a, a)])) for a in (1, 2)}
    return {"mean_loss_db": loss, "visible": loss[1] >= THRESHOLD_DB}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=5)
    args = parser.parse_args()
    device = torch.device(args.device)
    model = inner_model(args.drunet, device)
    sd = bias_sd()
    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    starts = [int(v) for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    mats = u018_pilot.rsblur.matrices()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in dev_ids[: args.cases]:
        sc = s_scene(args.root, case, starts, stream, mats, device)
        reference = np.array(Image.open(args.root / f"train/sharp/{case:06d}.png").convert("RGB"))
        ones, w = torch.ones_like(sc.mask), torch.zeros(3, dtype=torch.float64)

        def psnr(n, sc=sc, ones=ones, w=w, reference=reference):
            x = restore_inner(model, sc, sc.operator(n, w), ones, sc.mask)
            return gyroblur_metrics(x.cpu(), reference)["psnr_db"]

        truth = psnr(torch.zeros(7, dtype=torch.float64))
        row = {"case": case, "truth": truth, "loss": {}}
        for k in LEVELS:
            row["loss"][str(k)] = truth - psnr(bias(case, k, sd))
        rows.append(row)
        print("CASE", json.dumps(row), flush=True)
        with (args.out_dir / "rows.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
    summary = {"sd": sd.tolist(), "cases": len(rows)} | reading(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("VISIBILITY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
