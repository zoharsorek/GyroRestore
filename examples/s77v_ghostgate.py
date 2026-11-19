#!/usr/bin/env python3
"""019 §77v: does the residual carry the gyro ghost? Gate for an in-loop residual refiner
(reports/s77v-ghostgate-preregistration.md; auditor fixes A1–A3 applied).

The 51 §77o-b crops, input p (Y with the §77r eval H′). Stage 1 of the §77p chain is replicated
twice on the same y, mask and σ: under H′ (z1, v1, r1 = M (y − H′ z1)) and under the exact H (v1h).
Primary target d1 = luma(v1 − v1h): the H′-induced part of the stage-1 output (descriptive:
e1 = luma(v1 − x)). Each predictor set is fitted to the target by a ridge linear filter (taps
dense to ±6 px, every 2nd px out to ±R, R from the crop's max |H′ − H| displacement), on the even
cells of a 32-px checkerboard (pixels at stride 2), and scored by held-out R² on the odd cells:
    z      [z1]                  what the chain already has
    zr     [z1, r1]              + the y-space residual
    zb     [z1, H′ᵀ r1]          + the back-projected residual (auditor: ≈ ρ (z1 − y), no new info)
    zr_sh  [z1, r1 of crop i+1]  shuffled control
ΔR² = R²(zr) − R²(z): the linearly recoverable ghost information the residual adds.

    python examples/s77v_ghostgate.py --out DIR [--device mps] [--limit N]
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

R_MAX, DENSE, RIDGE, BLOCK, STRIDE = 24, 6, 1e-3, 32, 2
SETS = ("z", "zr", "zb", "zr_sh")
SMOKED = (4923, 1471)  # seen in the mechanics smokes; sensitivity line excludes them


def luma(v):
    return v.mean(0).double()


def taps(radius):
    """Per-axis offsets: every pixel to ±DENSE, then every 2nd pixel out to ±radius."""
    one = sorted({o for o in range(-radius, radius + 1) if abs(o) <= DENSE or o % 2 == 0})
    return [(dy, dx) for dy in one for dx in one]


def held_out_r2(target, preds, scope, radius):
    """Ridge linear filter over taps(radius) per predictor (+ bias), fitted on the even cells of a
    BLOCK-px checkerboard and scored by R² on the odd cells, over `scope` pixels at STRIDE
    (H×W float64). Checkerboard, not top/bottom halves: half-crop content shift gave R² −1.9."""
    h, w = target.shape
    ys, xs = torch.meshgrid(torch.arange(0, h, STRIDE), torch.arange(0, w, STRIDE), indexing="ij")
    keep = scope[ys, xs]
    ys, xs = ys[keep], xs[keep]
    tp = taps(radius)
    cols = []
    for pr in preds:
        padded = F.pad(pr[None, None], (radius,) * 4)[0, 0]
        cols += [padded[ys + radius + dy, xs + radius + dx] for dy, dx in tp]
    a = torch.stack(cols + [torch.ones_like(cols[0])], 1)
    even = (ys // BLOCK + xs // BLOCK) % 2 == 0
    t = target[ys, xs]
    af, tf = a[even], t[even]
    gram = af.T @ af
    gram += RIDGE * gram.diagonal().mean() * torch.eye(len(gram), dtype=gram.dtype)
    coef = torch.linalg.solve(gram, af.T @ tf)
    res = t[~even] - a[~even] @ coef
    return float(1 - res.square().sum() / (t[~even] - t[~even].mean()).square().sum())


def displacement(hom_a, hom_b, shape):
    """Max pixel distance between where hom_a and hom_b send the same point (17×17 grid)."""
    h, w = shape
    gy, gx = torch.meshgrid(
        torch.linspace(0, h - 1, 17, dtype=torch.float64),
        torch.linspace(0, w - 1, 17, dtype=torch.float64),
        indexing="ij",
    )
    pts = torch.stack([gx.flatten(), gy.flatten(), torch.ones(17 * 17, dtype=torch.float64)])
    qa, qb = hom_a.cpu().double() @ pts, hom_b.cpu().double() @ pts
    return float((qa[:, :2] / qa[:, 2:] - qb[:, :2] / qb[:, 2:]).norm(dim=1).max())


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
    if len(op.homographies) != len(op_p.homographies):
        raise ValueError("H and H′ pose counts differ")
    shift = displacement(op_p.homographies, op.homographies, (384, 384))
    radius = int(min(R_MAX, max(2, math.ceil(shift))))
    sup = support & op_p.mask.cpu()
    mask, sigma = blind(y, sup)
    m3 = mask[None].expand_as(y).float().to(dev)
    yd = y.to(dev)
    with torch.no_grad():
        z1, v1, r1 = stage1(yd, op_p, m3, phys, sigma)
        _, v1h, _ = stage1(yd, op, m3, phys, sigma)  # same y, mask, σ; exact H
        maps = dict(d1=v1 - v1h, e1=v1 - x.to(dev), z1=z1, r1=r1, b1=op_p.adjoint(r1))
    maps = {k: luma(v.cpu()) for k, v in maps.items()}
    scope = masks(x, sup)["score"] & mask
    var = lambda v: float(v[scope].var())  # noqa: E731
    info = dict(
        sigma=sigma, shift=shift, radius=radius, var_ratio=var(maps["d1"]) / var(maps["e1"])
    )
    return maps, scope, info


def main():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, save, split_stream
    from s77t_hybrid import physics, sidecar

    from gyrorestore import rsblur

    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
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
    for i, (item, m, scope, info) in enumerate(prepared):
        other = prepared[(i + 1) % len(prepared)][1]  # fixed derangement (shuffled control)
        preds = dict(z=[m["z1"]], zr=[m["z1"], m["r1"]], zb=[m["z1"], m["b1"]],
                     zr_sh=[m["z1"], other["r1"]])  # fmt: skip
        row = dict(case=item["case"], group=item["group"], **info)
        for target in ("d1", "e1"):
            row[target] = {s: held_out_r2(m[target], preds[s], scope, info["radius"]) for s in SETS}
        rows.append(row)
        print("FIT", item["case"], info["radius"], json.dumps(row["d1"]), flush=True)
    path = out / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sidecar(path)

    def verdict(sub, target):
        if not sub:
            return None
        g = lambda s: np.array([r[target][s] for r in sub])  # noqa: E731
        d, d_sh = g("zr") - g("z"), g("zr_sh") - g("z")
        p90 = float(np.percentile(d_sh, 90))
        above = int((d > p90).sum())
        return dict(
            n=len(sub),
            median_r2={s: float(np.median(g(s))) for s in SETS},
            median_delta_r=float(np.median(d)),
            median_delta_b=float(np.median(g("zb") - g("z"))),
            shuffled_p90=p90,
            above_shuffled_p90=above,
            alive=bool(np.median(d) >= 0.10 and above >= math.ceil(0.70 * len(sub))),
        )

    rest = [r for r in rows if r["case"] not in SMOKED]
    res = dict(n=len(rows), primary=verdict(rows, "d1"), descriptive_e1=verdict(rows, "e1"),
               sensitivity_without_smoked=verdict(rest, "d1"),
               median_var_ratio=float(np.median([r["var_ratio"] for r in rows])),
               median_radius=float(np.median([r["radius"] for r in rows])))  # fmt: skip
    res["gate"] = "ALIVE" if res["primary"]["alive"] else "DEAD"
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))
    print("GATE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
