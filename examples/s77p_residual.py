#!/usr/bin/env python3
"""019 §77p-D: data-consistency residual of GyroDeblurNet's output under our gyro H (descriptive).

r = ‖M(y − H x̂)‖ / ‖M y‖ and ρ = ‖M(y − H x̂)‖ / (σ̂ √|M|), x̂ = GDN's output through the 8-bit
display encode/decode, M = support ∧ ¬light_y, σ̂ = current8's blind σ (floor 0.005). Real: the
R20 scenes (§70 inputs.pt, gdn_cached.png). Synthetic floor: the 51 §77o-b crops, GDN re-run on
Y (O0) and on y2f (O2f). See reports/s77p-residual-preregistration.md.

    python examples/s77p_residual.py --out DIR [--device mps]
"""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import encode  # noqa: E402
from s73_g2 import S70  # noqa: E402
from s77o_oracle import render  # noqa: E402

BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(u8):
    return torch.from_numpy((u8.astype(np.float32) / 255) ** 2.2).permute(2, 0, 1)


def stats(y, hx, mask, sigma):
    res = (y - hx) * mask
    n = float(mask.sum())
    return dict(r=float(res.norm() / (y * mask).norm()), rho=float(res.norm() / (sigma * n**0.5)),
                sigma=sigma, pixels=n)  # fmt: skip


def save_map(path, y, hx, mask):
    Image.fromarray(encode(((y - hx).abs() * mask * 8).clamp(0, 1))).save(path)
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")


def main():
    from s_fair_eval import light_y

    from gyrorestore.operator import MotionBlur
    from gyrorestore.pnp import blind_sigma

    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    args = a.parse_args()
    dev, out = torch.device(args.device), Path(args.out)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    rows, keep = [], {}
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"]:
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
        xh = decode(np.asarray(Image.open(S70 / scene / "gdn_cached.png").convert("RGB")))
        hx = op.forward(xh.to(dev)).cpu()
        mask = d["data_support"][None].expand_as(y).float()
        # blind σ, floor 0.005, as the synthetic sets (inputs.pt's σ has §70's 7.65/255 floor)
        sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), d["data_support"].numpy()), 0.005)
        row = dict(set="real", case=scene, **stats(y, hx, mask, sigma))
        rows.append(row)
        keep[scene] = (y, hx, mask)
        print("REAL", scene, round(row["r"], 4), round(row["rho"], 2), flush=True)
    for scene in sorted(keep, key=lambda s: -next(r["rho"] for r in rows if r["case"] == s))[:3]:
        save_map(out / "maps" / f"real_{scene}.png", *keep[scene])
    del keep

    import s72_b1b as b1b
    from s71_phase0 import gdn_field
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import gyrodeblur, hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.perturb import Perturbation

    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    old = {json.loads(r)["case"]: json.loads(r)
           for r in (BENCH / "s77ob-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    from s68_controls import masks
    from s77_e1 import psnr

    repro = []
    for i, item in enumerate(crops):
        case, top, left = item["case"], item["top"], item["left"]
        g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
        g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
        h, w = hprime.poses(g)
        op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
        support = op.mask.cpu()
        x, blur, sat = (b1b.crop(b1b.load(n, case), top, left)
                        for n in ("sharp", "avg_blur", "sat_mask"))  # fmt: skip
        hxt = MotionBlur(h.double(), w.double(), (384, 384), cache_entries=0).forward(x.double())
        hxf = torch.where(support, hxt.float(), blur)
        draw = rsblur.sample(np.random.default_rng(case))
        y0, _ = render(blur, sat, draw, mats, seed=case + 1)
        y2f, _ = render(hxf, torch.zeros_like(sat), draw, mats, seed=case + 1)
        field = gdn_field(op, (384, 384)).to(dev)
        for name, y in (("O0", y0), ("O2f", y2f)):
            with torch.no_grad():
                g_out = gyrodeblur.predict(gdn, y.to(dev), field).cpu()
            if name == "O0":
                scope = masks(x, support)["score"]
                repro.append(abs(psnr(g_out, x, scope, True) - old[case]["gdn"]["disp"]))
            xh = decode(encode(g_out))
            hx = op.forward(xh.to(dev)).cpu()
            m = support & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
            sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), m.numpy()), 0.005)
            mask = m[None].expand_as(y).float()
            rows.append(dict(set=name, case=case, **stats(y, hx, mask, sigma)))
            if name == "O0" and i < 3:
                save_map(out / "maps" / f"synth_O0_{case}.png", y, hx, mask)
        print("SYN", case, [round(r["rho"], 2) for r in rows[-2:]], flush=True)
    with open(out / "rows.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    summary = {"gdn_repro_max_abs_db": max(repro)}
    for s in ("real", "O0", "O2f"):
        v = np.array([r["rho"] for r in rows if r["set"] == s])
        rv = np.array([r["r"] for r in rows if r["set"] == s])
        summary[s] = dict(n=len(v), rho_q=np.percentile(v, [10, 25, 50, 75, 90]).round(3).tolist(),
                          r_median=float(np.median(rv)))  # fmt: skip
    med, o0 = summary["real"]["rho_q"][2], summary["O0"]["rho_q"]
    if med > o0[4]:
        summary["reading"] = "points to H error if the maps show edge doubling"
    elif o0[1] <= med <= o0[3]:
        summary["reading"] = "does not point to H error"
    else:
        summary["reading"] = "ambiguous"
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for f in ("rows.jsonl", "summary.json"):
        Path(f"{out / f}.sha256").write_text(sha256(out / f) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
