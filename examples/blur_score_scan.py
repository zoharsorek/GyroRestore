#!/usr/bin/env python3
"""015 Amendment 4: blur-model score scan. Which GT-free score is lowest at the true H on S?

PROTOCOL (015 A4; frozen before any output):

  Cases     the 3 S dev cases of 015 A3 check M1 (dev_ids[:3]); true H = clean-gyro H
            (nuisance 0, w 0). Never S test, V1, or 016 frames. No sharp image is read.
  Grid      t_d in -20 .. +20 ms, step 2.5 ms (17 points), all else at truth; plus a rotation
            offset of -1 and +1 deg on the case's M1 axis (x, y, z for cases 1-3).
  Fixed     support M = the scene's support at the truth (valid & ~light), for every point;
            sigma = max(blind sigma of y on M, 7.65/255) (floor3), one per case.
  Restore   x = the 018 model, untrained (frozen DRUNet, 8 iterations, CG 10), full support.
  Scores    (lower = better H)
    a  heldout   015 A3's 2-fold held-out reblur (negative control: failed M1)
    b  red       [mean_M (H x - y)^2 + mean_M (x - D(x))^2] / sigma^2   (lambda = 1, frozen)
    c  sparsity  ||grad x||_1 / ||grad x||_2 on M (Krishnan et al. 2011)
    d  denoiser  mean_M (x - D(x))^2 / sigma^2
            D = the frozen DRUNet at sigma.
  PASS      a score passes iff on ALL 3 cases (i) its argmin over the 19 points is a t_d point
            within 2.5 ms of the truth, and (ii) its value at t_d -10, +10 ms and at both
            rotation offsets is >= 1.05 x its value at the truth.
  Choice    among passers: the largest worst-case rise (min over cases and those 4 points of
            value / value at truth). None passing: the GT-free fit line stops (019 fallback).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from blind_fit import (  # noqa: E402
    FLOOR,
    checkerboard,
    heldout,
    inner_model,
    reblur,
    restore_inner,
    s_scene,
)

TD_GRID_MS = [-20 + 2.5 * k for k in range(17)]
ROT_DEG = (-1.0, 1.0)
AXES = (0, 1, 2)
RISE, STEP_MS = 1.05, 2.5
SCORES = ("heldout", "red", "sparsity", "denoiser")


def points(axis):
    """(label, nuisance) for the 19 grid points."""
    out = []
    for ms in TD_GRID_MS:
        n = torch.zeros(7, dtype=torch.float64)
        n[0] = ms * 1e-3
        out.append((f"td{ms:+g}", n))
    for deg in ROT_DEG:
        n = torch.zeros(7, dtype=torch.float64)
        n[4 + axis] = math.radians(deg)
        out.append((f"rot{deg:+g}", n))
    return out


def sparsity(x, support):
    """||grad x||_1 / ||grad x||_2 over forward differences with both ends in the support."""
    dx = (x[:, :, 1:] - x[:, :, :-1])[:, support[:, 1:] & support[:, :-1]]
    dy = (x[:, 1:] - x[:, :-1])[:, support[1:] & support[:-1]]
    g = torch.cat([dx.flatten(), dy.flatten()]).double()
    return float(g.abs().sum() / g.square().sum().sqrt())


def scores(model, sc, nuisance, sigma, folds):
    w = torch.zeros(3, dtype=torch.float64)
    support = sc.mask
    x = restore_inner(model, sc, sc.operator(nuisance, w), torch.ones_like(support), support)
    with torch.no_grad():
        data = float(reblur(sc, nuisance, w, x, support))
        residual = x - model.denoise(x, torch.tensor(sigma, device=x.device)).float()
        prior = float(residual[:, support].square().mean())
    held, _ = heldout(model, sc, nuisance, w, folds, support)
    return {
        "heldout": held,
        "red": (data + prior) / sigma**2,
        "sparsity": sparsity(x, support),
        "denoiser": prior / sigma**2,
        "data": data,
    }


def judge(case_rows):
    """case_rows: per case, {label: scores}. Returns per-score pass flags and worst rise."""
    out = {}
    for s in SCORES:
        ok, rises = True, []
        for rows in case_rows:
            truth = rows["td+0"][s]
            best = min(rows, key=lambda k: rows[k][s])
            near = best.startswith("td") and abs(float(best[2:])) <= STEP_MS
            r = [rows[k][s] / truth for k in ("td-10", "td+10", "rot-1", "rot+1")]
            ok &= near and min(r) >= RISE
            rises.append(min(r))
        out[s] = {"pass": bool(ok), "worst_rise": min(rises)}
    passers = [s for s in SCORES if out[s]["pass"]]
    choice = max(passers, key=lambda s: out[s]["worst_rise"]) if passers else None
    return out, choice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--points", type=int, default=None, help="smoke: first N points")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = inner_model(args.drunet, device)
    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    starts = [int(v) for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    mats = u018_pilot.rsblur.matrices()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    case_rows = []
    for case, axis in zip(dev_ids[: args.cases], AXES, strict=False):
        sc = s_scene(args.root, case, starts, stream, mats, device)
        sigma = max(u018_pilot.blind_sigma(sc.y_np, sc.mask.cpu().numpy()), FLOOR)
        board = torch.from_numpy(checkerboard(tuple(sc.shape))).to(sc.mask.device)
        rows = {}
        for label, nuisance in points(axis)[: args.points]:
            tick = time.perf_counter()
            rows[label] = scores(model, sc, nuisance, sigma, (board, ~board))
            print("POINT", case, label, json.dumps(rows[label]),
                  f"{time.perf_counter() - tick:.0f} s", flush=True)  # fmt: skip
        case_rows.append(rows)
        with (args.out_dir / "rows.jsonl").open("a") as f:
            f.write(json.dumps({"case": case, "axis": axis, "sigma": sigma, "rows": rows}) + "\n")
    if args.points is None:
        verdicts, choice = judge(case_rows)
        summary = {"cases": len(case_rows), "scores": verdicts, "choice": choice}
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print("SCAN", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
