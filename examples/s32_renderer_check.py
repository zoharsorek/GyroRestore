"""019 §32 fix rule item 1 (committed before output): which integration rule rendered
GyroBlur-Synth's blur? literature_reviewer (31 Oct, line-level): the released CMF code integrates
8 left-edge steps of h = 1.25 Δt (lag h/2 ≈ 2.97 ms); the paper interpolates the rates ×8. No
fitted parameter here.

Operators per patch (the true correction's model rates, identity at sample s5 = t 5Δt, the same K /
pivot / crop as hprime.poses, the knots Slerp-upsampled to the patch's pose count):
  CMF0   hprime.poses (the released CMF rule) at δ = 0;
  CMF−2.75  the same at δ = −2.75 ms (fitted, ce2c097's median; the reference to beat);
  CMF*   the CMF rule re-derived here (8 left steps of 1.25 Δt); must equal CMF0 (self-test);
  R1     rates linear ×8 per interval, 80 LEFT-edge steps of Δt/8;
  R2     the same rates, 80 TRAPEZOID steps of Δt/8.
Each on y_clean without the saturation term, object footprint excluded (s32_timing_sweep's region);
score rms(y_clean − H x_gt) / σ_n. Gamma variant (reviewer item 5) for the best of R1/R2 and for
CMF−2.75: y′ = srgb(H lin(x_gt)) (S3: warp, linearise, average; the stored PNGs display-encoded).
Reading:
  - R1 or R2 is the renderer iff its median ≤ 1.05 × CMF−2.75's median AND ≤ 0.9 × the other's;
    the fix then implements that rule (a convention, not a fitted number). Else not identified
    (fix rule fallback).
  - gamma names the cause on a patch whose rms drops below 0.4 σ_n; adopted globally only if it
    lowers the median by ≥ 10 % (then a pre-registered change of the data space, not here).
CPU, forward only, the 24 check-A patches.

    .venv/bin/python examples/s32_renderer_check.py --out DIR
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
from gyrorestore.hprime import _generator_rotation, correction, model_rates  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.recipe_head import SD  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402

FITTED_MS = -2.75


def compose(steps: torch.Tensor) -> torch.Tensor:
    """Per-step rotations (2n) → 2n + 1 knots, identity in the middle (CMF composition)."""
    n = len(steps) // 2
    eye = torch.eye(3, dtype=steps.dtype)
    pro, r = [], eye
    for i in range(n, 2 * n):
        r = steps[i] @ r
        pro.append(r)
    pre, r = [], eye
    for i in range(n - 1, -1, -1):
        r = r @ steps[i]
        pre.append(r.transpose(-1, -2))
    return torch.stack([*pre[::-1], eye, *pro])


def knots_rule(frame: torch.Tensor, rates: torch.Tensor, rule: str) -> torch.Tensor:
    """Knots under one integration rule over the 11 samples (10 intervals)."""
    dt = frame[1:] - frame[:-1]
    if rule == "cmf":  # 8 kept steps of 1.25 Δt, left edge (released code)
        idx = torch.tensor([i for i in range(10) if i % 5 != 4])
        frac = (idx % 5).to(rates)[:, None] / 4
        angle = (rates[idx] + (rates[idx + 1] - rates[idx]) * frac) * dt[idx, None] * (10 / 8)
    else:  # 80 steps of Δt / 8: left edge (r1) or trapezoid (r2) on linearly interpolated rates
        j = torch.arange(8, dtype=rates.dtype)[:, None] / 8
        lo = rates[:-1, None] + (rates[1:] - rates[:-1])[:, None] * j  # 10 × 8 × 3
        hi = rates[:-1, None] + (rates[1:] - rates[:-1])[:, None] * (j + 1 / 8)
        rate = lo if rule == "r1" else (lo + hi) / 2
        angle = (rate * (dt[:, None, None] / 8)).reshape(-1, 3)
    return compose(_generator_rotation(angle))


def poses_rule(g, pred, rule: str):
    """hprime.poses with the knots from knots_rule."""
    corr = correction(pred)
    rot = hprime.slerp(knots_rule(g.frame, model_rates(g, corr), rule), g.count)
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


def srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def lin(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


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
        row = ds.record(index[0] if isinstance(index, tuple) else index)
        top, left = (int(v) for v in batch.box[0])
        win = (slice(None), slice(top, top + WINDOW), slice(left, left + WINDOW))
        g, pred = batch.geometry[0], batch.recipe[0]
        h0, w0 = hprime.poses(g, pred)
        region = valid_mask(h0.float(), w0.float(), (WINDOW, WINDOW))
        region = region & ~batch.light[0, 0].bool() & inner_box()
        y = clean(row, mats, True)[win]
        foot = ((y - clean(row, mats, False)[win]).abs().amax(0) > 1e-6).float()[None, None]
        foot = F.max_pool2d(foot, 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
        keep = (region & ~foot).float()[None]
        x, sn = batch.sharp[0], float(batch.sigma_n[0])
        shifted = pred.clone()
        shifted[0] += FITTED_MS * 1e-3 / SD[0]
        ops = {
            "cmf0": (h0, w0), "cmf_fitted": hprime.poses(g, shifted),
            "cmf_star": poses_rule(g, pred, "cmf"), "r1": poses_rule(g, pred, "r1"),
            "r2": poses_rule(g, pred, "r2"),
        }  # fmt: skip
        self_test = float((ops["cmf_star"][0] - h0).abs().max())
        blur = {k: MotionBlur(h.float(), w.float(), (WINDOW, WINDOW)) for k, (h, w) in ops.items()}
        out = {"case": int(batch.case[0]), "sigma_n": sn, "self_test": self_test}
        for k, op in blur.items():
            out[k] = rms(y - op.forward(x), keep) / sn
        best = "r1" if out["r1"] <= out["r2"] else "r2"
        for k in (best, "cmf_fitted"):
            out[f"{k}_gamma"] = rms(y - srgb(blur[k].forward(lin(x))), keep) / sn
        rows.append(out)
        print(json.dumps(out), flush=True)
    med = {k: float(np.median([r[k] for r in rows])) for k in ("cmf0", "cmf_fitted", "r1", "r2")}
    win_rule = [k for k, o in (("r1", "r2"), ("r2", "r1"))
                if med[k] <= 1.05 * med["cmf_fitted"] and med[k] <= 0.9 * med[o]]  # fmt: skip
    summary = {"median": med, "renderer": win_rule[0] if win_rule else None,
               "max_self_test": max(r["self_test"] for r in rows)}  # fmt: skip
    (a.out / "rows.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, indent=1) + "\n"
    )
    print(json.dumps(summary), flush=True)
    print("RENDERER_DONE", flush=True)


if __name__ == "__main__":
    main()
