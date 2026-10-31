"""019 §32 diagnostic, h2 fine sweep (committed before output): is there a shared timing offset in
our operator vs S's generator, at half a gyro sample (−Δt/2 = −2.38 ms at 210 Hz)? CPU, forward
only, the 24 check-A patches; y_clean without the saturation term; object footprint excluded
(s32_residual_sources2.clean, DILATE).

  (f) all 24: the true correction's t_d shifted by δ ∈ FINE (−4 … 0 ms, 0.25 ms steps); per patch
      rms(y_clean − H′(δ) x_gt) / σ_n and the best δ.
  (w) the open cases 2370 5257 82: δ ∈ WIDE (−12 … +12 ms, 2 ms steps).
  (r) the open cases: x_gt re-referenced to the pose j steps from the middle, j ∈ −2 … 2
      (R_i → R_refᵀ R_i), at δ = 0.
Reading: median best δ over the 24 within −2.38 ± 0.5 ms AND ≥ 2/3 of patches within it = a
half-sample convention offset (fix it in hprime / the operator, regenerate the labels, re-run check
A). A shared δ elsewhere = an offset of that size (same follow-up). No shared δ = no convention
offset. (w)/(r): a best value away from 0 cutting rms below 0.4 σ_n names that case's cause.

    .venv/bin/python examples/s32_timing_sweep.py --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from s32_forward_check import rms  # noqa: E402
from s32_landscape import DEV, GYRO  # noqa: E402
from s32_residual_sources2 import DILATE, clean  # noqa: E402

from gyrorestore import hprime, rsblur  # noqa: E402
from gyrorestore.hprime import correction, knots, model_rates  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.recipe_head import SD  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402

FINE = tuple(round(-4.0 + 0.25 * i, 2) for i in range(17))
WIDE = tuple(float(v) for v in range(-12, 13, 2))
OPEN, REFS, HALF = (2370, 5257, 82), (-2, -1, 0, 1, 2), -2.38


def rereferenced(g, pred, j: int):
    """hprime.poses with every rotation taken relative to the pose j steps from the middle."""
    corr = correction(pred)
    rot = hprime.slerp(knots(g.frame, model_rates(g, corr)), g.count)
    rot = rot[g.count // 2 + j].transpose(-1, -2) @ rot
    k = g.k
    h = k @ rot.transpose(-1, -2) @ torch.linalg.inv(k)
    k2 = k.clone()
    k2[:2, :2] = k[:2, :2] * g.focal
    k2[:2, 2] = k[:2, 2] + (g.pivot - corr["pivot"])
    a = k2 @ torch.linalg.inv(k)
    h = a @ h @ torch.linalg.inv(a)
    top, left = g.box
    t = torch.eye(3, dtype=h.dtype)
    t_inv = t.clone()
    t[0, 2], t[1, 2], t_inv[0, 2], t_inv[1, 2] = left, top, -left, -top
    w = torch.ones(g.count, dtype=h.dtype)
    w[[0, -1]] = 0.5
    return t_inv @ h @ t, w / w.sum()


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
        row = ds.record(index[0] if isinstance(index, tuple) else index)
        top, left = (int(v) for v in batch.box[0])
        win = (slice(None), slice(top, top + WINDOW), slice(left, left + WINDOW))
        g, pred = batch.geometry[0], batch.recipe[0]
        h, w = (t.float() for t in hprime.poses(g, pred))
        region = valid_mask(h, w, (WINDOW, WINDOW)) & ~batch.light[0, 0].bool() & inner_box()
        y_obj = clean(row, mats, True)[win]
        foot = ((y_obj - clean(row, mats, False)[win]).abs().amax(0) > 1e-6).float()[None, None]
        foot = F.max_pool2d(foot, 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
        keep = (region & ~foot).float()[None]
        x, sn = batch.sharp[0], float(batch.sigma_n[0])

        def score(hh, ww, x=x, y=y_obj, keep=keep, sn=sn):
            return (
                rms(y - MotionBlur(hh.float(), ww.float(), (WINDOW, WINDOW)).forward(x), keep) / sn
            )

        def at(d, g=g, pred=pred):
            shifted = pred.clone()
            shifted[0] += d * 1e-3 / SD[0]
            return score(*hprime.poses(g, shifted))

        fine = {str(d): at(d) for d in FINE}
        out = {
            "case": case,
            "sigma_n": sn,
            "fine": fine,
            "best_fine": float(min(fine, key=fine.get)),
        }
        if case in OPEN:
            out["wide"] = {str(d): at(d) for d in WIDE}
            out["refs"] = {str(j): score(*rereferenced(g, pred, j)) for j in REFS}
        rows.append(out)
        print(json.dumps({k: v for k, v in out.items() if k != "fine"}), flush=True)
    best = np.array([r["best_fine"] for r in rows])
    near = np.abs(best - HALF) <= 0.5
    summary = {"median_best_ms": float(np.median(best)), "share_near_half": float(near.mean()),
               "half_sample_offset": bool(abs(np.median(best) - HALF) <= 0.5
                                          and near.mean() >= 2 / 3)}  # fmt: skip
    (a.out / "rows.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=1) + "\n"
    )
    print(json.dumps(summary), flush=True)
    print("TIMING_DONE", flush=True)


if __name__ == "__main__":
    main()
