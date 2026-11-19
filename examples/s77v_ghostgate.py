#!/usr/bin/env python3
"""019 §77v: does the residual carry the ghost? Gate for an in-loop residual refiner
(reports/s77v-ghostgate-preregistration.md).

The 51 §77o-b crops, inputs p (Y, the §77r eval H′; the test) and 0 (Y, exact H; reference).
Stage 1 of the §77p chain is replicated: z1 = CG solve from y, v1 = DRUNet(z1). Ghost target
e = luma(v1) − luma(x) (and the final x_phys − x). Each predictor set is fitted to e by a ridge
linear filter of radius R ≈ the blur length on the top half of the crop and scored by held-out
R² on the bottom half:
    z      [z1]                  what the chain already has
    zr     [z1, r1]              + the y-space residual r1 = M (y − H′ z1)
    zb     [z1, H′ᵀ r1]          + the back-projected residual (auditor: ≈ ρ (z1 − y), no new info)
    zr_sh  [z1, r1 of crop i+1]  shuffled control
ΔR² = R²(zr) − R²(z) is the information the residual adds beyond the iterate.

    python examples/s77v_ghostgate.py --out DIR [--device cpu] [--limit N]
"""

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

R_MAX, RIDGE, BLOCK = 12, 1e-3, 32
SETS = ("z", "zr", "zb", "zr_sh")


def luma(v):
    return v.mean(0).double()


def held_out_r2(target, preds, scope, radius):
    """Ridge linear filter (one (2R+1)² kernel per predictor) fit on the even cells of a
    BLOCK-pixel checkerboard, R² on the odd cells, over `scope` pixels (H×W float64). The
    checkerboard, not top/bottom halves: the smoke showed half-crop content shift (R² −1.9)."""
    k = 2 * radius + 1
    cols = [F.unfold(p[None, None], k, padding=radius)[0] for p in preds]  # (k², H·W) each
    a = torch.cat(cols).T  # (H·W, F)
    a = torch.cat([a, torch.ones_like(a[:, :1])], 1)
    h, w = target.shape
    rows, cols_ = torch.arange(h)[:, None] // BLOCK, torch.arange(w)[None] // BLOCK
    even = ((rows + cols_) % 2 == 0).flatten()
    t, s = target.flatten(), scope.flatten()
    fit, test = s & even, s & ~even
    af, tf = a[fit], t[fit]
    gram = af.T @ af
    gram += RIDGE * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype)
    coef = torch.linalg.solve(gram, af.T @ tf)
    res = t[test] - a[test] @ coef
    return float(1 - res.square().sum() / (t[test] - t[test].mean()).square().sum())


def stage1(y, op, m3, phys, sigma):
    from gyrorestore.solver import conjugate_gradient

    rho, sig = phys.schedule(sigma)
    r = rho[0].clone()
    solve = conjugate_gradient(lambda v: op.adjoint(op.forward(v) * m3) + r * v,
                               op.adjoint(y * m3) + r * y, initial=y, steps=phys.cg_steps,
                               rtol=phys.rtol, check=False)  # fmt: skip
    z1 = solve.image
    return z1, phys.denoise(z1, sig[0].clone()), m3 * (y - op.forward(z1))


def prepare(item, dev, phys, stream, mats):
    """Per input: luma maps of the targets and predictors, scope, blur radius."""
    from s68_controls import masks
    from s72_b1b import crop, load
    from s74_diag import blur_direction
    from s77o_oracle import render
    from s77r_eval import eval_perturbation
    from s77t_hybrid import blind

    from gyrorestore import hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    hp, wp = hprime.poses(hprime.geometry(case, 0, eval_perturbation(case), (top, left), 81,
                                          *stream, K))  # fmt: skip
    op_p = MotionBlur(hp.float().to(dev), wp.float().to(dev), (384, 384), cache_entries=50_000_000)
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    y, _ = render(blur, sat, rsblur.sample(np.random.default_rng(case)), mats, seed=case + 1)
    _, length = blur_direction(op.homographies, tuple(support.shape))
    radius = int(min(R_MAX, max(2, math.ceil(length))))
    out = {}
    for name, o, sup in (("p", op_p, support & op_p.mask.cpu()), ("0", op, support)):
        mask, sigma = blind(y, sup)
        m3 = mask[None].expand_as(y).float().to(dev)
        yd = y.to(dev)
        with torch.no_grad():
            z1, v1, r1 = stage1(yd, o, m3, phys, sigma)
            xf, _ = phys(yd, sigma, o, m3)
            rf = m3 * (yd - o.forward(xf))
            maps = dict(e1=v1 - x.to(dev), ef=xf - x.to(dev), z1=z1, xf=xf, r1=r1,
                        b1=o.adjoint(r1), rf=rf, bf=o.adjoint(rf))  # fmt: skip
        scope = masks(x, sup)["score"] & mask
        out[name] = dict({k: luma(v.cpu()) for k, v in maps.items()}, scope=scope, sigma=sigma)
    return out, radius


def main():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, save, split_stream
    from s77t_hybrid import physics, sidecar

    from gyrorestore import rsblur

    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    torch.manual_seed(0)
    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phys = physics(dev)
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    crops = crops[: args.limit]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    prepared = []
    for item in crops:
        t0 = time.time()
        prepared.append((item, *prepare(item, dev, phys, stream, mats)))
        print("PREP", item["case"], round(time.time() - t0, 1), flush=True)
    rows = []
    for i, (item, maps, radius) in enumerate(prepared):
        other = prepared[(i + 1) % len(prepared)][1]  # fixed derangement (shuffled control)
        row = dict(case=item["case"], group=item["group"], radius=radius)
        for name, m in maps.items():
            row[name] = dict(sigma=m["sigma"])
            for stage, (e, z, r, b) in (("1", ("e1", "z1", "r1", "b1")),
                                        ("f", ("ef", "xf", "rf", "bf"))):  # fmt: skip
                preds = dict(z=[m[z]], zr=[m[z], m[r]], zb=[m[z], m[b]],
                             zr_sh=[m[z], other[name][r]])  # fmt: skip
                row[name][stage] = {s: held_out_r2(m[e], preds[s], m["scope"], radius)
                                    for s in SETS}  # fmt: skip
        rows.append(row)
        print("FIT", item["case"], json.dumps(row["p"]["1"]), flush=True)
    path = out / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sidecar(path)
    res = dict(n=len(rows))
    for name in ("p", "0"):
        for stage in ("1", "f"):
            g = lambda s: np.array([r[name][stage][s] for r in rows])  # noqa: E731,B023
            d, d_sh = g("zr") - g("z"), g("zr_sh") - g("z")
            res[f"{name}{stage}"] = dict(
                median_r2={s: float(np.median(g(s))) for s in SETS},
                median_delta_r=float(np.median(d)),
                median_delta_b=float(np.median(g("zb") - g("z"))),
                shuffled_p90=float(np.percentile(d_sh, 90)),
                frac_delta_above_shuffled_p90=float(np.mean(d > np.percentile(d_sh, 90))),
            )  # fmt: skip
    p1 = res["p1"]
    res["gate_pass"] = bool(p1["median_delta_r"] >= 0.10
                            and p1["frac_delta_above_shuffled_p90"] >= 0.70)  # fmt: skip
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))
    print("GATE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
