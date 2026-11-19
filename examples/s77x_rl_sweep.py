#!/usr/bin/env python3
"""019 §77x: Richardson–Lucy data step with the pretrained DRUNet, iteration sweep
(reports/s77x-rl-sweep-preregistration.md).

select  the §77p pool's 8 val ids × 4 fixed GDN-recipe draws (256², exact H): PnP-RL with the
        off-the-shelf DRUNet and current8's DPIR levels for each inner-step schedule in
        SCHEDULES, plus current8 (C8) as reference; picks the schedule with the highest mean
        display PSNR (select.json). The 51 eval crops are never used for the choice.
eval    the 51 §77o-b crops, input 0 (GDN render, exact H): C8, RL* (the selected schedule) and
        GyroDeblurNet on the field of H (context; it has seen these crops); display PSNR, gyro
        echo, clipped fraction; PNGs and the labelled page (user, 19 Nov: sharp, y, CG +
        pretrained DRUNet, RL + pretrained DRUNet, GDN).

    python examples/s77x_rl_sweep.py select --out DIR [--device mps]
    python examples/s77x_rl_sweep.py eval --out DIR [--device mps] [--limit N]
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

EPS, REL = 1e-6, 0.1  # RL keeps pixels whose coverage Hᵀ M is below REL × its max (border fix)
# the 17 eval crops whose images the user saw in §77u (U-D1/U-D2; one was partial): auditor
# sensitivity line on the other 34
SHOWN_S77U = (734, 745, 1431, 1471, 1477, 2462, 2698, 2705, 2763, 3787, 3807, 4174, 4296, 4319,
              4487, 4923, 5130)  # fmt: skip
SCHEDULES = {
    "n5": [5] * 8,
    "n10": [10] * 8,
    "n20": [20] * 8,
    "n40": [40] * 8,
    "ramp": [5, 7, 9, 12, 17, 22, 30, 40],  # geometric 5 → 40 over the 8 stages
}


def richardson_lucy(x, y, op, m3, steps):
    """Masked RL, x ← x · Hᵀ(M y / Hx) / Hᵀ M, on pixels with coverage ≥ REL × max (§77u's
    near-zero threshold left rainbow fringes where few blur paths reach); others stay as given."""
    norm = op.adjoint(m3)
    seen = norm > REL * norm.amax()
    x, y = x.clamp_min(EPS), y.clamp_min(0)
    for _ in range(steps):
        ratio = op.adjoint(m3 * y / op.forward(x).clamp_min(EPS)) / norm.clamp_min(EPS)
        x = torch.where(seen, x * ratio, x)
    return x


def pnp_rl(y, op, m3, den, sigma, inner):
    """Per DPIR stage k: inner[k] masked RL steps from the previous image, then the DRUNet."""
    from gyrorestore.pnp import schedule

    _, levels = schedule(sigma, 8)
    z = y
    for n, s in zip(inner, levels, strict=True):
        z = den(richardson_lucy(z, y, op, m3, n), float(s))
    return z


def pretrained(dev):
    import s72_b1b as b1b

    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet

    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    return lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)


def disp_psnr(v, x, scope):
    from s77_e1 import psnr

    return psnr(v.cpu(), x, scope, True)


def do_select(args):
    from s77u_rl import current8

    from gyrorestore import rsblur
    from gyrorestore.operator import MotionBlur
    from gyrorestore.pnp import blind_sigma
    from gyrorestore.training.configs.s77p.prior import POOL
    from gyrorestore.training.datasets.exact_h import FLOOR, light_y, observe

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    den, mats = pretrained(dev), rsblur.matrices()
    manifest = json.loads((Path(POOL) / "manifest.json").read_text())
    rows = []
    for case in manifest["val"][: args.limit]:
        rec = torch.load(Path(POOL) / f"{case:06d}.pt", weights_only=True)
        x, support = rec["x"], rec["support"]
        op = MotionBlur(rec["h"].float().to(dev), rec["w"].float().to(dev), tuple(x.shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        inside = torch.zeros_like(support)
        inside[48:208, 48:208] = True  # the central 160 of 256 (as §68's central 192 of 384)
        for k in range(4):
            y = observe(rec, "dataset", np.random.default_rng([1, case, k]), mats).float()
            mask = support & ~light_y(y)
            sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), FLOOR)
            m3 = mask[None].expand_as(y).float().to(dev)
            scope = inside & support
            t0 = time.time()
            with torch.no_grad():
                row = dict(
                    case=case,
                    draw=k,
                    sigma=sigma,
                    C8=disp_psnr(current8(y.to(dev), op, m3, den, sigma), x, scope),
                )
                for name, inner in SCHEDULES.items():
                    row[name] = disp_psnr(pnp_rl(y.to(dev), op, m3, den, sigma, inner), x, scope)
            rows.append(row)
            print("VAL", case, k, round(time.time() - t0, 1), flush=True)
    means = {n: float(np.mean([r[n] for r in rows])) for n in ("C8", *SCHEDULES)}
    best = max(SCHEDULES, key=lambda n: means[n])
    res = dict(n=len(rows), means=means, selected=best, inner=SCHEDULES[best], rows=rows)
    (out / "select.json").write_text(json.dumps(res, indent=1) + "\n")
    from s77t_hybrid import sidecar

    sidecar(out / "select.json")
    print("SELECTED", best, json.dumps(means), flush=True)


def one(item, dev, gdn, den, inner, stream, mats, images):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s77o_oracle import render
    from s77t_hybrid import blind, echo_cov
    from s77u_rl import current8, save_images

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
    with torch.no_grad():
        arms = dict(
            C8=current8(y.to(dev), op, m3, den, sigma),
            RL=pnp_rl(y.to(dev), op, m3, den, sigma, inner),
            GDN=gyrodeblur.predict(gdn, y.to(dev), gdn_field(op, (384, 384)).to(dev)),
        )
    clipped = float((scope & ~mask).sum() / scope.sum())
    norm = op.adjoint(m3)  # auditor: score pixels RL leaves untouched (border, not data step)
    weak = (norm <= REL * norm.amax()).any(0).cpu()
    uncovered = float((scope & weak).sum() / scope.sum())
    row = dict(case=case, group=item["group"], sigma=sigma, clipped=clipped, uncovered=uncovered)
    hom = op.homographies
    row |= {k: dict(disp=disp_psnr(v, x, scope), echo=echo_cov(v.cpu(), x, hom, support))
            for k, v in arms.items()}  # fmt: skip
    save_images(images / str(case), dict(sharp=x, y=y, **arms))
    return row


def do_eval(args):
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, save, split_stream
    from s77t_hybrid import sidecar
    from s_fair_eval import cluster_bootstrap

    from gyrorestore import gyrodeblur, rsblur

    dev, out = torch.device(args.device), Path(args.out)
    sel = json.loads((out / "select.json").read_text())
    gdn, den = gyrodeblur.load_network(b1b.GDN, device=args.device), pretrained(dev)
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    rows = path.read_text().splitlines() if path.exists() else []
    done = {json.loads(r)["case"] for r in rows}
    with open(path, "a") as fh:
        for item in [c for c in crops if c["case"] not in done][: args.limit]:
            t0 = time.time()
            row = one(item, dev, gdn, den, sel["inner"], stream, mats, out / "images")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], round(time.time() - t0, 1), flush=True)
    sidecar(path)
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    groups = [r["group"] for r in rows]
    v = np.array([r["RL"]["disp"] - r["C8"]["disp"] for r in rows])
    low = np.array([r["clipped"] for r in rows]) <= np.median([r["clipped"] for r in rows])
    res = dict(
        n=len(rows), selected=sel["selected"], inner=sel["inner"],
        mean={a: float(np.mean([r[a]["disp"] for r in rows])) for a in ("C8", "RL", "GDN")},
        echo={a: float(np.median([r[a]["echo"] for r in rows])) for a in ("C8", "RL", "GDN")},
        rl_minus_c8=dict(mean=float(v.mean()), ci=cluster_bootstrap(v.tolist(), groups),
                         wins=int((v > 0).sum())),
        rl_minus_c8_low_clip=dict(n=int(low.sum()), mean=float(v[low].mean()),
                                  wins=int((v[low] > 0).sum())),
        rl_minus_c8_high_clip=dict(n=int((~low).sum()), mean=float(v[~low].mean()),
                                   wins=int((v[~low] > 0).sum())),
    )  # fmt: skip
    unseen = np.array([r["case"] not in SHOWN_S77U for r in rows])
    res["rl_minus_c8_unseen"] = dict(
        n=int(unseen.sum()), mean=float(v[unseen].mean()) if unseen.any() else None,
        ci=cluster_bootstrap(v[unseen].tolist(), list(np.array(groups)[unseen]))
        if unseen.sum() > 1 else None, wins=int((v[unseen] > 0).sum()))  # fmt: skip
    res["uncovered_score_share"] = dict(
        median=float(np.median([r["uncovered"] for r in rows])),
        max=float(np.max([r["uncovered"] for r in rows])))  # fmt: skip
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))
    page(out, sel)
    print("SWEEP_COMPLETE", flush=True)


def page(out, sel):
    from s77u_page import build

    rl = f"RL ({sel['selected']}: {sel['inner']} per stage) + pretrained DRUNet"
    columns = (
        ("sharp", "sharp (truth)"),
        ("y", "y: GDN recipe"),
        ("C8", "CG + pretrained DRUNet"),
        ("RL", rl),
        ("GDN", "GDN (seen crops)"),
    )
    build(out, columns, "§77x: CG vs RL data step (pretrained DRUNet) and GDN")  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["select", "eval"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    torch.manual_seed(0)
    {"select": do_select, "eval": do_eval}[args.mode](args)


if __name__ == "__main__":
    main()
