"""019 §32 diagnostic, h1 (committed before output; literature_reviewer's hypotheses): does the
true-corrected H′ model S's blur EXTENT? hprime.knots already reproduces the released generator's
10/8 dt stretch, idx % 5 skip, Euler signs and midpoint composition (h1/h2 as code), so this is
the empirical check that no extent scale is left.

Per check-A patch (same 24): poses of the true-corrected H′ with every pose's rotation scaled about
the middle pose, R_mid · exp(s · log(R_midᵀ R_i)), s ∈ S_GRID (pose count scaled with s, spacing
kept), and rms(y_clean − H′(s) x_gt) on the loss region (inner 256² ∧ valid(s = 1) ∧ ¬light).
Reading: median best s over the patches; s within [0.95, 1.05] on ≥ 2/3 of patches = extent is
right (h1 rejected); a consistent s outside it = an extent bug (fix, then re-run check A). Also
reports the residual at s = 1 vs at best s, each vs the frame's σ_n.
Device: MPS for speed, with the first CPU_CHECK patches recomputed on CPU (MPS rule).

    .venv/bin/python examples/s32_extent_fit.py --out DIR [--device mps]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s32_forward_check import clean_window, rms  # noqa: E402
from s32_landscape import DEV, GYRO  # noqa: E402

from gyrorestore import hprime, rsblur  # noqa: E402
from gyrorestore.hprime import correction, knots, model_rates, so3_log  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.recipe import so3_exp  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402

S_GRID = tuple(round(0.6 + 0.05 * i, 2) for i in range(19))  # 0.60 … 1.50
CPU_CHECK = 3


def scaled_poses(g, pred, s: float):
    """hprime.poses with each pose's rotation about the middle pose scaled by s."""
    corr = correction(pred)
    count = max(3, int(round(g.count * max(s, 1.0))) | 1)  # odd: the middle pose is a sample
    rot = hprime.slerp(knots(g.frame, model_rates(g, corr)), count)
    mid = rot[count // 2]
    rot = mid @ so3_exp(s * so3_log(mid.transpose(-1, -2) @ rot))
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
    h = t_inv @ h @ t
    w = torch.ones(count, dtype=h.dtype)
    w[[0, -1]] = 0.5
    return h, w / w.sum()


def fit(batch, row, mats, device: str) -> dict:
    g, pred = batch.geometry[0], batch.recipe[0]
    top, left = (int(v) for v in batch.box[0])
    h1, w1 = (t.float() for t in hprime.poses(g, pred))
    base = valid_mask(h1, w1, (WINDOW, WINDOW))
    region = (base & ~batch.light[0, 0].bool() & inner_box()).float()[None].to(device)
    x_gt = batch.sharp[0].to(device)
    y_clean = clean_window(row, mats, top, left).to(device)
    res = {}
    for s in S_GRID:
        h, w = (t.float().to(device) for t in scaled_poses(g, pred, s))
        op = MotionBlur(h, w, (WINDOW, WINDOW))
        res[s] = rms((y_clean - op.forward(x_gt)).cpu(), region.cpu())
    best = min(res, key=res.get)
    return {"rms": {str(k): v for k, v in res.items()}, "best_s": best, "rms_s1": res[1.0],
            "rms_best": res[best]}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--val", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assert 1.0 in S_GRID
    mats = rsblur.matrices()
    train = FramePatches(str(DEV / "frames"), "train", GYRO)
    val = FramePatches(str(DEV / "frames"), "val", GYRO)
    items = [(train, (i % len(train), 1000 + i)) for i in range(a.train)]
    items += [(val, i) for i in range(min(a.val, len(val)))]
    rows = []
    for n, (ds, index) in enumerate(items):
        batch = ds.collate_fn([ds[index]]).to("cpu")
        row = ds.record(index[0] if isinstance(index, tuple) else index)
        out = {"case": int(batch.case[0]), "psf": float(batch.psf_mean[0]),
               "sigma_n": float(batch.sigma_n[0]), **fit(batch, row, mats, a.device)}  # fmt: skip
        if n < CPU_CHECK and a.device != "cpu":
            cpu = fit(batch, row, mats, "cpu")
            out["cpu_best_s"], out["cpu_rms_s1"] = cpu["best_s"], cpu["rms_s1"]
            out["mps_cpu_max_rel"] = max(
                abs(out["rms"][k] - cpu["rms"][k]) / cpu["rms"][k] for k in cpu["rms"]
            )
        rows.append(out)
        print(json.dumps({k: v for k, v in out.items() if k != "rms"}), flush=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    best = np.array([r["best_s"] for r in rows])
    print(
        json.dumps(
            {
                "median_best_s": float(np.median(best)),
                "share_in_0.95_1.05": float(np.mean((best >= 0.95) & (best <= 1.05))),
            }
        )
    )
    print("EXTENT_DONE", flush=True)


if __name__ == "__main__":
    main()
