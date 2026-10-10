#!/usr/bin/env python3
"""What are the V1 hot residual edges? Translation (parallax), calibration, or moving objects.

PROTOCOL (committed with the region labels below before any fit is run; auditor's design
after the V1 residual map, a9f64f9, user's go "C then A"):

  Frames    the 20 calibration frames of reports/v1-a2-calibration.json (in-sample).
  Regions   hand-labelled coarse boxes (x0, y0, x1, y1 as fractions of the portrait array),
            drawn on the sharp frames only, before any fitted map existed: "moving"
            (people, which may move) and "foliage" (may move in wind). Precedence moving >
            foliage; "static" = the support minus both.
  Base      A2: camera_from_imu diag(1, -1, -1), t_d = +5 ms, w = 0; the frame's pose count
            at that calibration, frozen for every fit.
  Fits      per frame, gate_g's oracle machinery against x_gt (forward floor, Adam, 60 steps,
            lr 0.05, 015 scaled units), at HALF resolution (2 x 2 mean, K scaled):
              w      fronto-parallel translation w only (t_d fixed at +5 ms);
              theta  t_d (init +5 ms), gyro bias b, alignment dr; w = 0;
              both   all of them.
            With one frame per video theta is per-frame: weaker identifiability than 015's
            per-session theta (stated, not corrected).
  Maps      at FULL resolution, forward only: per-pixel energy e = sum_RGB (H x_gt - y)^2 on
            the support; hot = e >= the 95th percentile of the A2 energy (fixed threshold).
  Measure   per region, pooled over frames: the share of A2-hot pixels that are no longer
            hot after a fit ("disappear"), and the hot-pixel energy removed.
  Reading   per fit:  PARALLAX-LIKE  static disappear >= 0.30 and >= 2 x moving disappear;
                      NO-GAIN        static disappear < 0.10 (for w: the single-plane limit);
                      MIXED          otherwise.
  Fix       (before any attribution share was read; only the per-frame floor ratios of
            frames 0-4 had printed, absurd at up to 8x): maps are compared on the COMMON
            support, the intersection of the A2 and every fitted operator's valid mask; a
            fitted warp shifts the valid border and zero-padded border pixels had dominated.
  Never     restores anything; no V1 like-for-like, val/test or 016 frame is read.

    uv run --frozen python examples/v1_residual_attribution.py --root SUBSET_DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402

T_D_MS = 5.0
STEPS, LR = 60, 0.05
OUT = Path("reports/v1-residual-attribution")
FITS = {"w": ("w",), "theta": ("t_d", "b", "dr"), "both": ("t_d", "b", "dr", "w")}
# frame number -> region -> boxes (x0, y0, x1, y1), fractions of width 1080 / height 1920
LABELS = {
    0: {"moving": [(0, .08, .8, .42), (0, .42, .9, .75), (.35, .74, .85, .85)],
        "foliage": [(.85, 0, 1, 1)]},
    1: {"moving": [(.4, .36, .75, .55), (0, .55, .75, .75), (.45, .82, .75, 1)],
        "foliage": [(.5, 0, 1, .35), (.72, .35, 1, 1)]},
    2: {"moving": [(0, .05, .35, .75)], "foliage": []},
    3: {"moving": [(.24, .3, .7, .82)], "foliage": [(0, 0, 1, .22)]},
    4: {"moving": [(.38, 0, .75, .6), (.55, .6, .85, 1)], "foliage": [(.55, .3, 1, 1)]},
    5: {"moving": [(.3, .4, .8, .65)],
        "foliage": [(0, 0, 1, .38), (.55, .38, 1, 1), (0, .75, .55, 1)]},
    6: {"moving": [(0, .1, .65, 1)], "foliage": []},
    7: {"moving": [(.38, .25, .85, .45), (.6, .45, .8, .52), (.45, .68, .85, 1)],
        "foliage": [(.7, .4, 1, 1)]},
    8: {"moving": [(.3, .25, .75, .35), (.5, .45, .75, .55), (.45, .68, .75, .93)],
        "foliage": [(0, .72, .5, 1), (.55, 0, .75, .1)]},
    9: {"moving": [(.2, 0, .75, .45), (.6, .45, .95, .75)],
        "foliage": [(.45, .45, 1, 1), (.6, 0, 1, .3)]},
    10: {"moving": [(0, .1, .85, 1)], "foliage": []},
    11: {"moving": [(.05, 0, .85, .9)], "foliage": [(.75, 0, 1, 1)]},
    12: {"moving": [(.1, 0, .75, .75)], "foliage": []},
    13: {"moving": [(.65, .1, .85, .2), (.6, .5, .8, .62), (.35, .85, .75, 1)],
         "foliage": [(.6, .2, 1, .9)]},
    14: {"moving": [(0, .55, .3, .75)], "foliage": []},
    15: {"moving": [], "foliage": [(.75, .55, 1, .9)]},
    16: {"moving": [], "foliage": [(.05, 0, .7, .45), (.7, .82, 1, 1)]},
    17: {"moving": [(.6, .45, .95, .6)], "foliage": []},
    18: {"moving": [], "foliage": [(.75, .1, 1, 1)]},
    19: {"moving": [], "foliage": [(.3, 0, 1, .3)]},
}  # fmt: skip


def regions(labels, support):
    rows, cols = support.shape
    masks = {}
    for name in ("moving", "foliage"):
        m = np.zeros_like(support)
        for x0, y0, x1, y1 in labels[name]:
            m[int(y0 * rows) : int(y1 * rows), int(x0 * cols) : int(x1 * cols)] = True
        masks[name] = m
    masks["foliage"] &= ~masks["moving"]
    masks["static"] = support & ~masks["moving"] & ~masks["foliage"]
    return {k: v & support for k, v in masks.items()}


def halve(frame, base):
    frame.x, frame.y = (F.avg_pool2d(t[None], 2)[0] for t in (frame.x, frame.y))
    frame.shape = tuple(frame.x.shape[-2:])
    k = frame.k.clone()
    k[:2, :2] /= 2
    k[:2, 2] = (frame.k[:2, 2] + 0.5) / 2 - 0.5
    frame.k = k
    frame.poses = gate_g.pose_count(frame.times, frame.rates, frame.k, frame.start, frame.end,
                                    frame.shape, camera_from_imu=frame.align, nuisance=base)  # fmt: skip
    frame.mask = frame.operator(base, None).mask
    return frame


def fit(frame, keys):
    """gate_g.fit_video's Adam stage on one frame, t_d starting at the A2 +5 ms."""
    w_scale = [1 / ((frame.end - frame.start) * float(frame.k[0, 0]))]
    params = {"t_d": torch.tensor(T_D_MS, dtype=torch.float64, requires_grad=True),
              "b": torch.zeros(3, dtype=torch.float64, requires_grad=True),
              "dr": torch.zeros(3, dtype=torch.float64, requires_grad=True),
              "w": [torch.zeros(3, dtype=torch.float64, requires_grad=True)]}  # fmt: skip
    trainable = [p for k in keys if k != "w" for p in [params[k]]]
    trainable += params["w"] if "w" in keys else []
    optimizer = torch.optim.Adam(trainable, lr=LR)
    losses = []
    for _ in range(STEPS):
        nuisance, (w,) = gate_g.unpack(params, w_scale)
        loss = frame.floor(nuisance, w)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    nuisance, (w,) = gate_g.unpack(params, w_scale)
    return nuisance.detach(), w.detach(), losses


def energy(frame, nuisance, w):
    with torch.no_grad():
        op = frame.operator(nuisance, w)
        e = (op.forward(frame.x) - frame.y).square().sum(0).cpu().numpy()
        return e, op.mask.cpu().numpy()


def reading(share):
    if share["static"] >= 0.30 and share["static"] >= 2 * share["moving"]:
        return "PARALLAX-LIKE"
    return "NO-GAIN" if share["static"] < 0.10 else "MIXED"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    OUT.mkdir(parents=True, exist_ok=True)
    base = torch.zeros(7, dtype=torch.float64)
    base[0] = T_D_MS * 1e-3
    zero_w = torch.zeros(3, dtype=torch.float64)
    counts = {f: {r: [0, 0, 0.0, 0.0] for r in ("moving", "foliage", "static")} for f in FITS}
    rows = []
    for n, pick in enumerate(picks):
        folder = args.root / "GyroVD_Syn_train" / pick["video"]
        small = halve(gate_g.Frame(folder, pick["index"], device), base)
        fitted = {name: fit(small, keys) for name, keys in FITS.items()}
        full = gate_g.Frame(folder, pick["index"], device)
        full.poses = gate_g.pose_count(
            full.times, full.rates, full.k, full.start, full.end, full.shape,
            camera_from_imu=full.align, nuisance=base,
        )  # fmt: skip
        e_a2, support = energy(full, base, zero_w)
        maps = {name: energy(full, nuisance, w) for name, (nuisance, w, _) in fitted.items()}
        for _, valid in maps.values():
            support = support & valid  # common support: a fitted warp moves the valid border
        threshold = np.quantile(e_a2[support], 0.95)
        hot = (e_a2 >= threshold) & support
        masks = regions(LABELS[n], support)
        row = {"video": pick["video"], "index": pick["index"],
               "hot_pixels": {r: int((hot & m).sum()) for r, m in masks.items()}}  # fmt: skip
        for name, (nuisance, w, losses) in fitted.items():
            e_fit = maps[name][0]
            row[name] = {"nuisance": nuisance.tolist(), "w": w.tolist(),
                         "half_floor_ratio": losses[-1] / losses[0],
                         "full_floor_ratio": float(e_fit[support].sum() / e_a2[support].sum())}  # fmt: skip
            for region, m in masks.items():
                sel = hot & m
                c = counts[name][region]
                c[0] += int(sel.sum())
                c[1] += int((sel & (e_fit < threshold)).sum())
                c[2] += float(e_a2[sel].sum())
                c[3] += float(e_fit[sel].sum())
            if n < 6 and name == "both":
                image = gate_g.srgb_bytes(full.x).copy()
                for mask, colour in (
                    (hot, (255, 0, 0)),
                    ((e_fit >= threshold) & support, (0, 255, 255)),
                ):
                    image[mask] = (0.4 * image[mask] + 0.6 * np.array(colour)).astype(np.uint8)
                Image.fromarray(image).resize((540, 960)).save(OUT / f"{n}_a2red_bothcyan.png")
        rows.append(row)
        print(n, {k: round(row[k]["full_floor_ratio"], 3) for k in FITS}, flush=True)
    summary = {}
    for name in FITS:
        share = {r: (c[1] / c[0] if c[0] else None) for r, c in counts[name].items()}
        removed = {r: (1 - c[3] / c[2] if c[2] else None) for r, c in counts[name].items()}
        summary[name] = {"disappear": share, "hot_energy_removed": removed,
                         "hot_pixels": {r: c[0] for r, c in counts[name].items()},
                         "median_full_floor_ratio": float(np.median([r[name]["full_floor_ratio"] for r in rows])),
                         "reading": reading(share)}  # fmt: skip
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
