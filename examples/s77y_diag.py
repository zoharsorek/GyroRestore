#!/usr/bin/env python3
"""019 §77y amendment Y1 diagnostics, descriptive (reports/s77y-prl-preregistration.md).

split  PRL − C8 by the crop's masked mean ȳ at its median (dark vs bright), from rows.jsonl and
       the deterministic render and blind mask (no restore).
kkt    the first N eval crops in processing order: PRL re-run (also a repro gate: its display
       PSNR must equal rows.jsonl's within 1e-4 dB, auditor); per stage, the relative KKT
       residual at stop ‖(1/s)(a − Hᵀ(M y / Hz)) + β(z − v)‖ / (‖β(z − v)‖ + ε) (the objective's
       true gradient; all iterates stay > 0).

    python examples/s77y_diag.py split --run DIR
    python examples/s77y_diag.py kkt --run DIR [--device mps] [--limit 5]
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def crop_inputs(item, dev, stream, mats):
    from s72_b1b import crop, load
    from s77o_oracle import render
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
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    y, _ = render(blur, sat, rsblur.sample(np.random.default_rng(case)), mats, seed=case + 1)
    mask, sigma = blind(y, op.mask.cpu())
    return y, op, mask, sigma, x


def crops_and_stream():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import rsblur

    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    return crops, split_stream(SSD_ROOT, "train"), rsblur.matrices()


def do_split(args):
    run = Path(args.run)
    rows = {r["case"]: r for r in map(json.loads, (run / "rows.jsonl").read_text().splitlines())}
    crops, stream, mats = crops_and_stream()
    ybar, delta = [], []
    for item in crops:
        if item["case"] not in rows:
            continue
        y, _, mask, _, _ = crop_inputs(item, torch.device("cpu"), stream, mats)
        m = mask[None].expand_as(y)
        ybar.append(float(y[m].mean()))
        r = rows[item["case"]]
        delta.append(r["PRL"]["disp"] - r["C8"]["disp"])
    ybar, delta = np.array(ybar), np.array(delta)
    dark = ybar <= np.median(ybar)
    res = dict(median_ybar=float(np.median(ybar)),
               dark=dict(n=int(dark.sum()), mean=float(delta[dark].mean()),
                         wins=int((delta[dark] > 0).sum())),
               bright=dict(n=int((~dark).sum()), mean=float(delta[~dark].mean()),
                           wins=int((delta[~dark] > 0).sum())))  # fmt: skip
    (run / "split_ybar.json").write_text(json.dumps(res, indent=1) + "\n")
    from s77t_hybrid import sidecar

    sidecar(run / "split_ybar.json")
    print(json.dumps(res, indent=1))


def do_kkt(args):
    from s68_controls import masks
    from s77x_rl_sweep import disp_psnr, pretrained
    from s77y_prl import EPS, prl_stage

    from gyrorestore.pnp import schedule

    run, dev = Path(args.run), torch.device(args.device)
    rows = {r["case"]: r for r in map(json.loads, (run / "rows.jsonl").read_text().splitlines())}
    den = pretrained(dev)
    crops, stream, mats = crops_and_stream()
    out = []
    for item in crops[: args.limit]:
        y, op, mask, sigma, x = crop_inputs(item, dev, stream, mats)
        m3 = mask[None].expand_as(y).float().to(dev)
        yd = y.to(dev).clamp_min(0)
        a = op.adjoint(m3)
        s = sigma**2 / max(float((yd * m3).sum() / m3.sum()), EPS)
        rhos, levels = schedule(sigma, 8)
        z, stages = yd, []
        with torch.no_grad():
            for rho, level in zip(rhos, levels, strict=True):
                beta, v = float(rho) / sigma**2, z
                z, n = prl_stage(z, yd, op, m3, v, beta, s, a)
                grad = (a - op.adjoint(m3 * yd / op.forward(z).clamp_min(EPS))) / s
                grad = grad + beta * (z - v)
                rel = float(grad.norm() / ((beta * (z - v)).norm() + EPS))
                stages.append(dict(iters=n, kkt=rel))
                z = den(z, float(level))
        repro = disp_psnr(z, x, masks(x, op.mask.cpu())["score"])
        diff = abs(repro - rows[item["case"]]["PRL"]["disp"])
        out.append(dict(case=item["case"], stages=stages, repro_diff=diff))
        if diff > 1e-4:
            print("REPRO_FAIL", item["case"], diff, flush=True)
        print("KKT", item["case"], [round(st["kkt"], 4) for st in stages], flush=True)
    late = [st["kkt"] for r in out for st in r["stages"][4:]]
    res = dict(n=len(out), repro_ok=all(r["repro_diff"] <= 1e-4 for r in out),
               median_kkt_late=float(np.median(late)),
               converged=bool(np.median(late) <= 1e-2), rows=out)  # fmt: skip
    (run / "kkt.json").write_text(json.dumps(res, indent=1) + "\n")
    from s77t_hybrid import sidecar

    sidecar(run / "kkt.json")
    print("KKT_DONE median late", res["median_kkt_late"], flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["split", "kkt"])
    a.add_argument("--run", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int, default=5)
    args = a.parse_args()
    {"split": do_split, "kkt": do_kkt}[args.mode](args)


if __name__ == "__main__":
    main()
