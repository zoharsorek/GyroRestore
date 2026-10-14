#!/usr/bin/env python3
"""015 Amendment 4: blur-model score scan. Which GT-free score is lowest at the true H on S?

PROTOCOL (015 A4; frozen before any output):

  Cases     the 3 S dev cases of 015 A3 check M1 (dev_ids[:3]); true H = clean-gyro H
            (nuisance 0, w 0). Never S test, V1, or 016 frames.
  Grid      t_d in -20 .. +20 ms, step 2.5 ms (17 points), all else at truth; plus a rotation
            offset of -1 and +1 deg on the case's M1 axis (x, y, z for cases 1-3).
  Fixed     support M = the scene's support at the truth (valid & ~light), for every point;
            sigma = max(blind sigma of y on M, 7.65/255) (floor3), one per case.
  Restore   x = the 018 model, untrained (frozen DRUNet, 8 iterations, CG 10), full support.
  Scores    (lower = better H)
    a  heldout   015 A3's 2-fold held-out reblur: negative control (it failed M1), at t_d
                 -10, 0, +10 ms only, descriptive, not a candidate (A4 audit)
    b  red       [mean_M (H x - y)^2 + mean_M (x - D(x))^2] / sigma^2   (lambda = 1, frozen)
    c  sparsity  ||grad x||_1 / ||grad x||_2 on M (Krishnan et al. 2011)
    d  denoiser  mean_M (x - D(x))^2 / sigma^2
            D = the frozen DRUNet at sigma.
  PASS      a score passes iff on ALL 3 cases (i) its argmin over the 19 points is a t_d point
            within 2.5 ms of the truth, and (ii) its value at t_d -10, +10 ms and at both
            rotation offsets is >= 1.05 x its value at the truth.
  Also     restored PSNR per point, with the sharp image read after all scores (descriptive).
            One case per process (--case-index), then a judge-only call.
  Caveat   the support is fixed here; a real fit's support moves with H, so a pass here is
            necessary, not sufficient. The rerun of A3 check M1 (fit's own support) is the gate.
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
from PIL import Image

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

from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402

TD_GRID_MS = [-20 + 2.5 * k for k in range(17)]
ROT_DEG = (-1.0, 1.0)
AXES = (0, 1, 2)
RISE, STEP_MS = 1.05, 2.5
SCAN_PAD = 6  # gyro samples (4.76 ms) each side: brackets t_d +-20 ms; PAD 4 does not
SCORES = ("red", "sparsity", "denoiser")  # candidates
HELDOUT_AT = ("td-10", "td+0", "td+10")  # A4 audit: the control at 3 points only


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
    g = torch.cat([dx.flatten(), dy.flatten()]).cpu().double()  # MPS has no float64
    return float(g.abs().sum() / g.square().sum().sqrt())


def scores(model, sc, nuisance, sigma, folds, control):
    w = torch.zeros(3, dtype=torch.float64)
    support = sc.mask
    x = restore_inner(model, sc, sc.operator(nuisance, w), torch.ones_like(support), support)
    with torch.no_grad():
        data = float(reblur(sc, nuisance, w, x, support))
        residual = x - model.denoise(x, torch.tensor(sigma, device=x.device)).float()
        prior = float(residual[:, support].square().mean())
    held = heldout(model, sc, nuisance, w, folds, support)[0] if control else None
    return {
        "heldout": held,
        "red": (data + prior) / sigma**2,
        "sparsity": sparsity(x, support),
        "denoiser": prior / sigma**2,
        "data": data,
    }, x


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
    """One case per process (A4 audit: each run <= ~10 min); `judge` once all 3 are in."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--case-index", type=int, choices=(0, 1, 2), help="omit: judge only")
    parser.add_argument("--labels", nargs="+", default=None, help="smoke: only these points")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / "rows.jsonl"
    if args.case_index is None:
        done = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
        if sorted(r["index"] for r in done) != [0, 1, 2]:
            raise SystemExit("need exactly the 3 full cases in rows.jsonl")
        verdicts, choice = judge([r["rows"] for r in sorted(done, key=lambda r: r["index"])])
        control = {r["case"]: {k: r["rows"][k]["heldout"] for k in HELDOUT_AT} for r in done}
        summary = {"scores": verdicts, "choice": choice, "heldout_control": control}
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print("SCAN", json.dumps(summary), flush=True)
        return
    device = torch.device(args.device)
    model = inner_model(args.drunet, device)
    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    starts = [int(v) for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    mats = u018_pilot.rsblur.matrices()
    case, axis = dev_ids[args.case_index], AXES[args.case_index]
    sc = s_scene(args.root, case, starts, stream, mats, device, SCAN_PAD)
    sigma = max(u018_pilot.blind_sigma(sc.y_np, sc.mask.cpu().numpy()), FLOOR)
    board = torch.from_numpy(checkerboard(tuple(sc.shape))).to(sc.mask.device)
    rows, images = {}, {}
    for label, nuisance in points(axis):
        if args.labels and label not in args.labels:
            continue
        tick = time.perf_counter()
        rows[label], images[label] = scores(
            model, sc, nuisance, sigma, (board, ~board), label in HELDOUT_AT
        )
        print("POINT", case, label, f"{time.perf_counter() - tick:.0f} s", flush=True)
    # A4 audit: the sharp image is read only after every score is computed (descriptive)
    reference = np.array(Image.open(args.root / f"train/sharp/{case:06d}.png").convert("RGB"))
    for label, image in images.items():
        rows[label]["psnr"] = gyroblur_metrics(image.cpu(), reference)["psnr_db"]
    record = {"index": args.case_index, "case": case, "axis": axis, "sigma": sigma, "rows": rows}
    if args.labels is None:
        with rows_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
    else:
        print("SMOKE", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
