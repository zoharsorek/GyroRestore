#!/usr/bin/env python3
"""019 §10 (b): why does our H miss S's generator on about a quarter of the dev cases?

PROTOCOL (thesis_auditor, 17 Oct; local, S dev only, nothing restored or selected):
  Cases     the 150 dev cases of reports/s-headroom-step0.json; "tail" = its 36 cases with model
            floor > noise floor, "rest" = the other 114. Floors as step 0 (sigma_noisy): luma,
            rms(H x - y_clean) on H's valid mask minus sat_mask.
  Variants  of H, each against step 0's H (ours: exposure_homographies, pose count from the
            generator field at 2 px spacing):
              gen9      B6's generator field (motion_field.generate), its 9 released poses
              gen_dense the same field resampled to 2 px spacing
              ours_x2   ours with twice the poses (sampling density)
            and one support diagnostic (not an H change): ours on the valid mask eroded 16 px.
  Features  per case, descriptive: blur extent (generator mean path, px), mean |rate|, rate
            curvature (mean |second difference|), saturated fraction, start index.
  Rule      a variant is ATTRIBUTED as a cause iff its median floor ratio (variant / ours) on the
            tail is <= 0.70 AND its median ratio on the rest is <= 1.02. Adoption also needs
            physical validity for real cameras; a variant that copies B6's generator is recorded
            as S-specific. Features: Spearman rho with the floor, reported only.

    uv run python examples/tail_diagnosis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from sigma_noisy import SPACING, our_operator  # noqa: E402

from gyrorestore.benchmark import LUMA, K  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402

ROOT = Path("data/GyroBlur-Synth")
VARIANTS = ("gen9", "gen_dense", "ours_x2", "ours_eroded16")


def floor(op, sharp, y, sat, erode=0):
    with torch.no_grad():
        pred = op.forward(torch.from_numpy(sharp @ LUMA)[None]).numpy()[0]
    valid = op.mask.numpy()
    if erode:
        valid = binary_erosion(valid, iterations=erode)
    mask = valid & ~(sat.max(-1) > 0)
    return float(np.sqrt(np.mean((pred - y)[mask] ** 2)))


def attributed(ratios_tail, ratios_rest):
    return bool(np.median(ratios_tail) <= 0.70 and np.median(ratios_rest) <= 1.02)


def demo():
    assert attributed([0.5, 0.6, 0.7], [1.0, 0.99, 1.01])
    assert not attributed([0.8, 0.8], [1.0])
    assert not attributed([0.5], [1.05, 1.1])


def main():
    demo()
    step0 = json.loads(Path("reports/s-headroom-step0.json").read_text())["per_case"]
    ids, base, noise = step0["ids"], np.array(step0["model"]), np.array(step0["noise"])
    tail = base > noise
    starts = [int(x) for x in (ROOT / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    rows = [r.split() for r in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    read = lambda d, c: np.array(Image.open(ROOT / f"train/{d}/{c}.png").convert("RGB"), np.float32) / 255  # noqa: E731, E501
    k = np.array(K)
    out = []
    for case in ids:
        sharp, y, sat = read("sharp", case), read("avg_blur", case) @ LUMA, read("sat_mask", case)
        s = starts[int(case) - 1]
        t, w = stream_t[s : s + 11], stream_w[s : s + 11]
        field = generate(t, w, k, y.shape)
        count = len(field.operator(spacing=SPACING, intrinsics=k).weights)
        ours = our_operator(stream_t, stream_w, s, y.shape, count)
        row = {"case": case, "ours": floor(ours, sharp, y, sat),
               "gen9": floor(field.operator(), sharp, y, sat),
               "gen_dense": floor(field.operator(spacing=SPACING, intrinsics=k), sharp, y, sat),
               "ours_x2": floor(our_operator(stream_t, stream_w, s, y.shape, 2 * count - 1),
                                sharp, y, sat),
               "ours_eroded16": floor(ours, sharp, y, sat, erode=16),
               "extent_px": field.path_length(), "mean_rate": float(np.abs(w).mean()),
               "curvature": float(np.abs(np.diff(w, 2, axis=0)).mean()),
               "sat_fraction": float((sat.max(-1) > 0).mean()), "start": s}  # fmt: skip
        out.append(row)
        print("CASE", json.dumps(row), flush=True)
    ours = np.array([r["ours"] for r in out])
    summary = {"cases": len(out), "tail": int(tail.sum()),
               "ours_matches_step0_max_abs": float(np.abs(ours - base).max()),
               "variants": {}}  # fmt: skip
    for v in VARIANTS:
        ratio = np.array([r[v] for r in out]) / ours
        summary["variants"][v] = {"median_ratio_tail": float(np.median(ratio[tail])),
                                  "median_ratio_rest": float(np.median(ratio[~tail])),
                                  "attributed": attributed(ratio[tail], ratio[~tail])}  # fmt: skip
    summary["features"] = {}
    for f in ("extent_px", "mean_rate", "curvature", "sat_fraction", "start"):
        x = np.array([r[f] for r in out])
        rho, p = spearmanr(x, ours)
        summary["features"][f] = {"rho_with_floor": float(rho), "p": float(p),
                                  "median_tail": float(np.median(x[tail])),
                                  "median_rest": float(np.median(x[~tail]))}  # fmt: skip
    Path("reports/s-tail-diagnosis.json").write_text(
        json.dumps({"summary": summary, "rows": out}, indent=1) + "\n")  # fmt: skip
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
