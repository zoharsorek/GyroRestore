"""019 §32 diagnostic after h1 (committed before output): what drives the forward mismatch on the 5
bad check-A patches (rms(y_clean − H′_true x_gt) 1.2–2.6 σ_n: cases 2370 4585 5257 82 58) vs the 5
near-exact ones (≤ 0.19 σ_n: 5236 5434 4620 1412 134)? CPU, forward only, the same windows.

Per patch, on the loss region (inner 256² ∧ valid ∧ ¬light):
  (s) saturation: y_clean_nosat = rsblur.synthesize(avg_blur, sat_mask = 0, noise=False);
      rms(y_clean − H′ x) vs rms(y_clean_nosat − H′ x), and rms of the saturation term itself.
  (c) clipping: share of x_gt pixels ≥ 0.99 in the window.
  (d) h3 pose density: rms(y_clean_nosat − H′ x), the record's pose count vs 8× (≈ 0.25 px).
Reading: the bad patches drop below 0.4 σ_n under (s) = the dataset's saturation term is the
source (mask or model it); under (d) = pose density (raise it); neither = timing / acceleration
(h2 next). Diagnostic only.

    .venv/bin/python examples/s32_residual_sources.py --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from s32_extent_fit import scaled_poses  # noqa: E402
from s32_forward_check import rms  # noqa: E402
from s32_landscape import DEV, GYRO  # noqa: E402

from gyrorestore import hprime, perturb, rsblur  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402

BAD, GOOD = (2370, 4585, 5257, 82, 58), (5236, 5434, 4620, 1412, 134)
DENSE = 8


def clean(row: dict, mats, saturation: bool) -> torch.Tensor:
    case, p = int(row["case"]), perturb.Perturbation(**row["perturbation"])
    image = Image.open(r27.ROOT / f"train/sat_mask/{case:06d}.png").convert("RGB")
    sat = torch.from_numpy(np.array(image, np.float32) / 255)
    sat = sat if saturation else torch.zeros_like(sat)
    draw = rsblur.sample(np.random.default_rng(case))
    return rsblur.synthesize(r27.read_clean(case, p), sat, draw, mats, noise=False).permute(2, 0, 1)


def dense_poses(g, pred, factor: int):
    """scaled_poses at s = 1 with factor× the pose count (same path, finer sampling)."""
    return scaled_poses(replace(g, count=(g.count - 1) * factor + 1), pred, 1.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mats = rsblur.matrices()
    train = FramePatches(str(DEV / "frames"), "train", GYRO)
    val = FramePatches(str(DEV / "frames"), "val", GYRO)
    items = [(train, (i % len(train), 1000 + i)) for i in range(16)]
    items += [(val, i) for i in range(8)]
    rows = []
    for ds, index in items:
        batch = ds.collate_fn([ds[index]]).to("cpu")
        case = int(batch.case[0])
        if case not in BAD + GOOD:
            continue
        row = ds.record(index[0] if isinstance(index, tuple) else index)
        top, left = (int(v) for v in batch.box[0])
        win = (slice(None), slice(top, top + WINDOW), slice(left, left + WINDOW))
        g, pred = batch.geometry[0], batch.recipe[0]
        h, w = (t.float() for t in hprime.poses(g, pred))
        region = valid_mask(h, w, (WINDOW, WINDOW)) & ~batch.light[0, 0].bool() & inner_box()
        region = region.float()[None]
        x = batch.sharp[0]
        model = MotionBlur(h, w, (WINDOW, WINDOW)).forward(x)
        hd, wd = (t.float() for t in dense_poses(g, pred, DENSE))
        model_dense = MotionBlur(hd, wd, (WINDOW, WINDOW)).forward(x)
        y_sat, y_nosat = clean(row, mats, True)[win], clean(row, mats, False)[win]
        sn = float(batch.sigma_n[0])
        out = {
            "case": case, "group": "bad" if case in BAD else "good", "sigma_n": sn,
            "rms_sat": rms(y_sat - model, region) / sn,
            "rms_nosat": rms(y_nosat - model, region) / sn,
            "rms_sat_term": rms(y_sat - y_nosat, region) / sn,
            "rms_nosat_dense": rms(y_nosat - model_dense, region) / sn,
            "clip_share": float((x >= 0.99).float().mean()),
            "poses": [len(h), len(hd)],
        }  # fmt: skip
        rows.append(out)
        print(json.dumps(out), flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("SOURCES_DONE", flush=True)


if __name__ == "__main__":
    main()
