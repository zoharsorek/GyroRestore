#!/usr/bin/env python3
"""019 §77y: penalised Richardson–Lucy, the faithful swap of CG inside current8
(reports/s77y-prl-preregistration.md).

Per DPIR stage k, CG solves  min_z ½‖M(y − Hz)‖² + (ρ_k/2)‖z − v‖²  to convergence. Dividing by σ²
gives the Gaussian data term (1/2σ²)‖·‖² with the penalty (ρ_k/2σ²)‖z − v‖². PRL replaces the
data term by the Poisson one at the same curvature:
    min_{z ≥ 0}  (1/s) Σ_M [ (Hz) − y log Hz ]  +  (β_k/2) ‖z − v‖²,   β_k = ρ_k / σ²,  s = σ² / ȳ
(s: the shot scale for which the Poisson variance s·ȳ equals σ² at the mean masked signal ȳ).
Solved by penalised EM (De Pierro 1995). With a = Hᵀ M 1, e = Hᵀ(M y / H z_t), per pixel:
    β z² + (a/s − β v) z − z_t e / s = 0   →   z = (−b + √(b² + 4βc)) / 2β
(b = a/s − β v, c = z_t e / s). β → 0 recovers plain RL; a = 0 gives z = v (no data: keep the
denoiser output, as CG does). Iterated from z = v until ‖Δz‖/‖z‖ < TOL or MAX_ITERS.

eval  the 51 §77o-b crops, input 0 (GDN render, exact H): C8, PRL, RL5 (§77x's plain n5) and GDN
      (context, seen); display PSNR, echo, σ, clipped fraction, PRL iteration counts; PNGs; page.

    python examples/s77y_prl.py --out DIR [--device mps] [--limit N]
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

TOL, MAX_ITERS, EPS = 1e-4, 500, 1e-6


def prl_stage(z, y, op, m3, v, beta, s, a):
    """One penalised-EM prox solve from z; returns the solution and the iteration count."""
    z, n = z.clamp_min(EPS), 0
    while n < MAX_ITERS:
        n += 1
        e = op.adjoint(m3 * y / op.forward(z).clamp_min(EPS))
        b = a / s - beta * v
        c = z * e / s
        root = torch.sqrt(b.square() + 4 * beta * c)
        # the positive root without cancellation: 2c/(b + √·) when b > 0 (small β: the RL limit)
        new = torch.where(b > 0, 2 * c / (b + root).clamp_min(EPS), (root - b) / (2 * beta))
        new = new.clamp_min(EPS)
        change = float((new - z).norm() / z.norm().clamp_min(EPS))
        z = new
        if change < TOL:
            break
    return z, n


def pnp_prl(y, op, m3, den, sigma):
    """current8 with the CG solve replaced by the penalised-Poisson prox (same schedule, σ, mask,
    denoiser); returns the image and the per-stage iteration counts."""
    from gyrorestore.pnp import schedule

    rhos, levels = schedule(sigma, 8)
    y = y.clamp_min(0)
    a = op.adjoint(m3)
    s = sigma**2 / max(float((y * m3).sum() / m3.sum()), EPS)
    z, its = y, []
    for rho, level in zip(rhos, levels, strict=True):
        z, n = prl_stage(z, y, op, m3, z, float(rho) / sigma**2, s, a)
        its.append(n)
        z = den(z, float(level))
    return z, its


def one(item, dev, gdn, den, stream, mats, images):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s77o_oracle import render
    from s77t_hybrid import blind, echo_cov
    from s77u_rl import current8, save_images
    from s77x_rl_sweep import disp_psnr, pnp_rl

    from gyrorestore import gyrodeblur, hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    y, _ = render(blur, sat, rsblur.sample(np.random.default_rng(case)), mats, seed=case + 1)
    scope = masks(x, support)["score"]
    mask, sigma = blind(y, support)
    m3 = mask[None].expand_as(y).float().to(dev)
    yd = y.to(dev)
    with torch.no_grad():
        prl, its = pnp_prl(yd, op, m3, den, sigma)
        arms = dict(C8=current8(yd, op, m3, den, sigma), PRL=prl,
                    RL5=pnp_rl(yd, op, m3, den, sigma, [5] * 8),
                    GDN=gyrodeblur.predict(gdn, yd, gdn_field(op, (384, 384)).to(dev)))  # fmt: skip
    clipped = float((scope & ~mask).sum() / scope.sum())
    row = dict(case=case, group=item["group"], sigma=sigma, clipped=clipped, prl_iters=its)
    hom = op.homographies
    row |= {k: dict(disp=disp_psnr(v, x, scope), echo=echo_cov(v.cpu(), x, hom, support))
            for k, v in arms.items()}  # fmt: skip
    save_images(images / str(case), dict(sharp=x, y=y, **arms))
    return row


def main():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, save, split_stream
    from s77t_hybrid import sidecar
    from s77u_page import build
    from s77x_rl_sweep import pretrained
    from s_fair_eval import cluster_bootstrap

    from gyrorestore import gyrodeblur, rsblur

    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    torch.manual_seed(0)
    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gdn, den = gyrodeblur.load_network(b1b.GDN, device=args.device), pretrained(dev)
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    rows = path.read_text().splitlines() if path.exists() else []
    done = {json.loads(r)["case"] for r in rows}
    with open(path, "a") as fh:
        for item in [c for c in crops if c["case"] not in done][: args.limit]:
            t0 = time.time()
            row = one(item, dev, gdn, den, stream, mats, out / "images")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], round(time.time() - t0, 1), row["prl_iters"], flush=True)
    sidecar(path)
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    groups = [r["group"] for r in rows]
    arms = ("C8", "PRL", "RL5", "GDN")
    v = np.array([r["PRL"]["disp"] - r["C8"]["disp"] for r in rows])
    sig = np.array([r["sigma"] for r in rows])
    hi = sig > np.median(sig)
    res = dict(
        n=len(rows),
        mean={k: float(np.mean([r[k]["disp"] for r in rows])) for k in arms},
        echo={k: float(np.median([r[k]["echo"] for r in rows])) for k in arms},
        prl_minus_c8=dict(mean=float(v.mean()), ci=cluster_bootstrap(v.tolist(), groups),
                          wins=int((v > 0).sum())),
        prl_minus_c8_high_sigma=dict(n=int(hi.sum()), mean=float(v[hi].mean()),
                                     wins=int((v[hi] > 0).sum())),
        prl_minus_c8_low_sigma=dict(n=int((~hi).sum()), mean=float(v[~hi].mean()),
                                    wins=int((v[~hi] > 0).sum())),
        echo_prl_minus_c8_wins=int(sum(r["PRL"]["echo"] < r["C8"]["echo"] for r in rows)),
        prl_iters_max=int(max(max(r["prl_iters"]) for r in rows)),
        prl_stages_at_cap=int(sum(n >= MAX_ITERS for r in rows for n in r["prl_iters"])),
    )  # fmt: skip
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))
    columns = (
        ("sharp", "sharp (truth)"),
        ("y", "y: GDN recipe"),
        ("C8", "CG + pretrained DRUNet"),
        ("PRL", "penalised RL + pretrained DRUNet"),
        ("RL5", "plain RL ×5 + pretrained (§77x)"),
        ("GDN", "GDN (seen crops)"),
    )
    build(out, columns, "§77y: CG vs penalised RL (pretrained DRUNet)")  # fmt: skip
    print("PRL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
