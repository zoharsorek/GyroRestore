#!/usr/bin/env python3
"""019 §77u: Richardson–Lucy post-processing of x_phys, descriptive control
(reports/s77u-rl-preregistration.md).

The 51 §77o-b crops, inputs 0 (Y, exact H) and p (Y, the §77r eval H′): x_phys (§77p, blind σ)
then K = 10 masked RL iterations from x_phys under the same operator; display PSNR and the
gyro-echo covariance at K = 0 (= x_phys) and K = 10.

    python examples/s77u_rl.py --out DIR [--device mps] [--limit N]
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

K, EPS = 10, 1e-6
PNP_INNER = 5  # RL steps per stage in PnP-RL (8 stages from the §77p σ schedule)


def richardson_lucy(x, y, op, m3, steps):
    """Masked RL: x ← x · Hᵀ(M y / Hx) / Hᵀ M; pixels H′ never reaches (Hᵀ M ≈ 0) stay as given."""
    norm = op.adjoint(m3)
    seen = norm > EPS
    x, y = x.clamp_min(EPS), y.clamp_min(0)
    for _ in range(steps):
        ratio = op.adjoint(m3 * y / op.forward(x).clamp_min(EPS)) / norm.clamp_min(EPS)
        x = torch.where(seen, x * ratio, x)
    return x


def pnp_rl(y, op, m3, phys, sigma):
    """PnP-RL (user, 19 Nov): RL replaces the CG data step; per stage, PNP_INNER masked RL steps
    from the previous denoised image, then the frozen §77p DRUNet at that stage's σ. Starts at y."""
    _, sig = phys.schedule(sigma)
    z = y
    for s in sig:
        z = phys.denoise(richardson_lucy(z, y, op, m3, PNP_INNER), s)
    return z


def pnp_rl_ots(y, op, m3, den, sigma):
    """A2 (auditor, 19 Nov): PnP-RL with the off-the-shelf DRUNet and current8's DPIR schedule,
    so PNPRL_ots − current8 isolates the data step (RL vs CG) with no co-trained denoiser."""
    from gyrorestore.pnp import schedule

    _, levels = schedule(sigma, 8)
    z = y
    for s in levels:
        z = den(richardson_lucy(z, y, op, m3, PNP_INNER), float(s))
    return z


def current8(y, op, m3, den, sigma):
    from gyrorestore.pnp import restore_pnp

    return restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma, stages=8,
                       cg_steps=1500, rtol=1e-6, mask=m3 > 0).image  # fmt: skip


def save_images(folder, images):
    """Display-encoded PNGs (r_gyroblur_real.encode) of input 0, with a shasum -c sidecar."""
    import hashlib

    from PIL import Image
    from r_gyroblur_real import encode

    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, v in images.items():
        Image.fromarray(encode(v.cpu())).save(folder / f"{name}.png")
        digest = hashlib.sha256((folder / f"{name}.png").read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}.png")
    (folder / "files.sha256").write_text("\n".join(lines) + "\n")


def one(item, dev, phys, den, stream, mats, images=None):
    from s68_controls import masks
    from s72_b1b import crop, load
    from s77_e1 import psnr
    from s77o_oracle import render
    from s77r_eval import eval_perturbation
    from s77t_hybrid import blind, echo_cov

    from gyrorestore import hprime, rsblur
    from gyrorestore.benchmark import K as KMAT
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, KMAT)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    hp, wp = hprime.poses(hprime.geometry(case, 0, eval_perturbation(case), (top, left), 81,
                                          *stream, KMAT))  # fmt: skip
    op_p = MotionBlur(hp.float().to(dev), wp.float().to(dev), (384, 384), cache_entries=50_000_000)
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    y, _ = render(blur, sat, rsblur.sample(np.random.default_rng(case)), mats, seed=case + 1)
    scope = masks(x, support)["score"]
    row = dict(case=case, group=item["group"])
    for name, o, sup in (("0", op, support), ("p", op_p, support & op_p.mask.cpu())):
        mask, sigma = blind(y, sup)
        m3 = mask[None].expand_as(y).float().to(dev)
        with torch.no_grad():
            xp, _ = phys(y.to(dev), sigma, o, m3)
            xr = richardson_lucy(xp, y.to(dev), o, m3, K)
            xq = pnp_rl(y.to(dev), o, m3, phys, sigma)
            xc = current8(y.to(dev), o, m3, den, sigma)
            xo = pnp_rl_ots(y.to(dev), o, m3, den, sigma)
        arms = (("K0", xp), (f"K{K}", xr), ("PNPRL", xq), ("C8", xc), ("PNPRL_ots", xo))
        row[name] = {k: dict(disp=psnr(v.cpu(), x, scope, True),
                             echo=echo_cov(v.cpu(), x, op.homographies, support))
                     for k, v in arms}  # fmt: skip
        row[name]["sigma"] = sigma  # auditor: blind Gaussian σ per crop, reported beside RL
        if name == "0" and images is not None:  # user, 19 Nov: visual ringing/ghosting check
            save_images(images / str(case), dict(sharp=x, y=y, **dict(arms)))
    return row


def main():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, save, split_stream
    from s77t_hybrid import physics, sidecar
    from s_fair_eval import cluster_bootstrap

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
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet

    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    den = lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)  # noqa: E731
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    rows = path.read_text().splitlines() if path.exists() else []
    done = {json.loads(r)["case"] for r in rows}
    with open(path, "a") as fh:
        for item in [c for c in crops if c["case"] not in done][: args.limit]:
            t0 = time.time()
            fh.write(json.dumps(one(item, dev, phys, den, stream, mats, out / "images")) + "\n")
            fh.flush()
            print("DONE", item["case"], round(time.time() - t0, 1), flush=True)
    sidecar(path)
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    groups = [r["group"] for r in rows]
    res = dict(n=len(rows), K=K)
    arms = ("K0", f"K{K}", "PNPRL", "C8", "PNPRL_ots")
    for i in ("0", "p"):
        res[i] = dict(
            mean={k: float(np.mean([r[i][k]["disp"] for r in rows])) for k in arms},
            echo={k: float(np.median([r[i][k]["echo"] for r in rows])) for k in arms},
        )
        for k, ref in ((f"K{K}", "K0"), ("PNPRL", "K0"), ("PNPRL_ots", "C8")):
            v = np.array([r[i][k]["disp"] - r[i][ref]["disp"] for r in rows])
            res[i][f"{k}_minus_{ref}"] = dict(mean=float(v.mean()), wins=int((v > 0).sum()),
                                             ci=cluster_bootstrap(v.tolist(), groups))  # fmt: skip
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))
    print("RL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
