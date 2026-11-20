#!/usr/bin/env python3
"""019 §77ad: plain masked Richardson–Lucy with the gyro H, no denoiser, as one more R20 column
(reports/s77ad-plain-rl-r20-preregistration.md; user, 20 Nov).

select  the §77x dev samples (§77p pool 8 val ids × 4 fixed GDN-recipe draws, 256², exact H):
        one 200-iteration RL run from x₀ = y, read out at N ∈ GRID; N* = highest mean display
        PSNR on the central 160² ∧ support (ties within TIE dB → smaller N). §77x's C8/RL5 means
        on the same samples are copied in for context.
r20     the 20 §70 scenes (y, measured-gyro H, data_support): RL at N*; the §77y page's images
        are copied (that page untouched) and the RL column added to a new page.

    python examples/s77ad_rl_plain.py select --out DIR [--device mps]
    python examples/s77ad_rl_plain.py r20 --out DIR [--device mps] [--limit N]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

GRID, TIE = (1, 2, 3, 5, 7, 10, 20, 50), 0.1  # AD1: extended down (N* = 10 was the edge)
BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
S77X, S77Y = BENCH / "s77x-rl-sweep", BENCH / "s77y-r20"


def rl_path(y, op, m3, grid):
    """Plain RL from x₀ = y, the iterate at each N in grid (one run; richardson_lucy unchanged)."""
    from s77x_rl_sweep import richardson_lucy

    x, done, out = y, 0, {}
    for n in grid:
        x = richardson_lucy(x, y, op, m3, n - done)
        done, out[n] = n, x
    return out


def do_select(args):
    from s77t_hybrid import sidecar
    from s77x_rl_sweep import disp_psnr

    from gyrorestore import rsblur
    from gyrorestore.operator import MotionBlur
    from gyrorestore.training.configs.s77p.prior import POOL
    from gyrorestore.training.datasets.exact_h import light_y, observe

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mats = rsblur.matrices()
    sweep = json.loads((S77X / "select.json").read_text())["rows"]
    ref = {(r["case"], r["draw"]): r for r in sweep}
    rows = []
    for case in json.loads((Path(POOL) / "manifest.json").read_text())["val"]:
        rec = torch.load(Path(POOL) / f"{case:06d}.pt", weights_only=True)
        x, support = rec["x"], rec["support"]
        op = MotionBlur(rec["h"].float().to(dev), rec["w"].float().to(dev), tuple(x.shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        inside = torch.zeros_like(support)
        inside[48:208, 48:208] = True
        for k in range(4):  # the §77x samples and seeds
            y = observe(rec, "dataset", np.random.default_rng([1, case, k]), mats).float()
            m3 = (support & ~light_y(y))[None].expand_as(y).float().to(dev)
            with torch.no_grad():
                path = rl_path(y.to(dev), op, m3, GRID)
            row = dict(case=case, draw=k, C8=ref[(case, k)]["C8"], RL5=ref[(case, k)]["n5"],
                       y=disp_psnr(y, x, inside & support))  # fmt: skip
            row |= {f"n{n}": disp_psnr(v, x, inside & support) for n, v in path.items()}
            rows.append(row)
            print("VAL", case, k, {n: round(v, 2) for n, v in row.items() if n[0] == "n"},
                  flush=True)  # fmt: skip
    arms = [f"n{n}" for n in GRID]
    means = {n: float(np.mean([r[n] for r in rows])) for n in (*arms, "C8", "RL5", "y")}
    order = sorted(arms, key=lambda n: -means[n])
    best = order[0]
    if means[order[0]] - means[order[1]] <= TIE:
        best = min(order[:2], key=lambda n: int(n[1:]))
    same = sum((r[order[0]] > r[order[1]]) for r in rows)
    res = dict(n=len(rows), means=means, selected=best, iterations=int(best[1:]),
               top_two_same_order=same, weak=bool(same < 22), rows=rows)  # fmt: skip
    (out / "select.json").write_text(json.dumps(res, indent=1) + "\n")
    sidecar(out / "select.json")
    print("SELECTED", best, json.dumps({n: round(v, 2) for n, v in means.items()}), flush=True)


def do_r20(args):
    from PIL import Image
    from r_gyroblur_real import encode
    from s73_g2 import S70
    from s77t_hybrid import sidecar
    from s77u_page import build

    from gyrorestore.operator import MotionBlur

    dev, out = torch.device(args.device), Path(args.out)
    n = json.loads((out / "select.json").read_text())["iterations"]
    rows = []
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"][: args.limit]:
        t0 = time.time()
        dest = out / "images" / scene
        dest.mkdir(parents=True, exist_ok=True)
        for png in (S77Y / "images" / scene).glob("*.png*"):  # copies; the §77y page untouched
            shutil.copy2(png, dest / png.name)
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
        m3 = d["data_support"][None].expand_as(y).float().to(dev)
        with torch.no_grad():
            rl = rl_path(y.to(dev), op, m3, (n,))[n]
        Image.fromarray(encode(rl.cpu())).save(dest / "RL.png")
        sidecar(dest / "RL.png")
        rows.append(dict(case=scene, iterations=n, seconds=round(time.time() - t0, 1)))
        print("R20", scene, rows[-1], flush=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sidecar(out / "rows.jsonl")
    columns = (
        ("y", "y: real (R20)"),
        ("RL", f"plain RL ×{n}, no denoiser (§77ad)"),
        ("RL5", "plain RL ×5 + pretrained DRUNet, 8 stages (§77x)"),
        ("C8", "CG + pretrained DRUNet (§70 stored)"),
        ("PRL", "penalised RL + pretrained DRUNet (§77y)"),
        ("P0B", "ours: CG + our DRUNet (§77p, blind σ)"),
        ("GDN", "GDN (cached)"),
    )
    note = (f"RL: plain masked Richardson–Lucy from y with the measured-gyro H, {n} iterations, "
            "no prior; N chosen on §77p dev val (32 samples), never on R20. All other columns "
            "use a denoiser; P0B uses blind σ, C8/PRL/RL5 §70's σ 0.03. Inspection only: "
            "nothing is tuned or chosen on R20.")  # fmt: skip
    build(out, columns, "§77ad R20: + plain RL without denoiser, real", note)
    print("R20_DONE", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["select", "r20"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    {"select": do_select, "r20": do_r20}[args.mode](args)


if __name__ == "__main__":
    main()
