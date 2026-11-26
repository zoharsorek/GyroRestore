#!/usr/bin/env python3
"""019 §72 B1b: the forward-model ladder on fresh TRAIN crops (pre-registered before output).

Per crop (reports/s72-b1b-crops.json): clean geometry (all perturbations zero, 81 poses), the
dataset chain replayed as §67 (full frame, rsblur draw rng(case), noise Generator(case)):
  R0 H·X · R1 avg_blur · R2b + colour round trip + saturation · Rsat H·X + saturation only (A2) ·
  R3 + Poisson–Gaussian noise, DPIR at σ 0.005 (PRIMARY noise step) and at blind σ ·
  R2b at R3's blind σ (descriptive)
--check adds R4 = fp16(R3) at blind σ and an oracle-σ row at R3 (realised noise RMS).
DPIR-8 §69 tight, mask = support ∩ ¬light_y(y). GyroDeblurNet with the clean field at every rung
(descriptive: GyroDeblurNet was trained on this split).

    python examples/s72_b1b.py --out DIR [--device mps] [--cases ...] [--rungs ...] [--check]
"""

import os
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
from s68_controls import masks, measures  # noqa: E402
from s71_phase0 import gdn_field  # noqa: E402
from s72_fgmask import fg_mask  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore import gyrodeblur, hprime, rsblur  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.perturb import Perturbation  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

ROOT = Path(os.environ.get("GYROBLUR_SYNTH", "."))
CROPS = Path(__file__).resolve().parents[2] / "records/s72-b1b-crops.json"
DRUNET = Path(os.environ.get("DRUNET_CHECKPOINT", "weights/drunet_color.pth"))
GDN = Path(os.environ.get("GDN_CHECKPOINT", "weights/gdn_synth_epoch300.pt"))
RUNGS = ("R0", "R1", "R2b", "Rsat", "R3_fixed", "R3_blind", "R2b_at_R3sigma")
FLOOR = 0.005


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crop(image, top, left):
    return image[top : top + 384, left : left + 384].permute(2, 0, 1).contiguous()


def load(name, case):
    path = ROOT / "train" / name / f"{case:06d}.png"
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"), dtype=np.float32)) / 255


def build(case, top, left, stream, mats):
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    full = {n: load(n, case) for n in ("sharp", "avg_blur", "sat_mask")}
    draw = rsblur.sample(np.random.default_rng(case))
    det = rsblur.synthesize(full["avg_blur"], full["sat_mask"], draw, mats, noise=False)
    noisy = rsblur.synthesize(full["avg_blur"], full["sat_mask"], draw, mats,
                              torch.Generator().manual_seed(case), noise=True)  # fmt: skip
    return h, w, draw, dict(X=crop(full["sharp"], top, left), R1=crop(full["avg_blur"], top, left),
                            sat=crop(full["sat_mask"], top, left), R2b=crop(det, top, left),
                            R3=crop(noisy, top, left))  # fmt: skip


def run_crop(item, dev, dru, gdn, stream, mats, rungs, check):
    case, top, left = item["case"], item["top"], item["left"]
    h, w, draw, im = build(case, top, left, stream, mats)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000,
                    gather_adjoint=False)  # fmt: skip
    support = op.mask.cpu()
    x = im["X"]
    hx = op.forward(x.to(dev)).cpu()
    rsat = rsblur.synthesize(hx.permute(1, 2, 0), im["sat"].permute(1, 2, 0), draw, mats,
                             noise=False).permute(2, 0, 1)  # fmt: skip
    scopes = masks(x, support)
    fg = fg_mask(im["R1"], hx, support)
    scopes |= dict(fg=scopes["score"] & fg, bg=scopes["score"] & ~fg)
    field = gdn_field(op, (384, 384)).to(dev)
    obs = dict(R0=hx, R1=im["R1"], R2b=im["R2b"], Rsat=rsat, R3=im["R3"],
               R4=im["R3"].half().float())  # fmt: skip

    def blind(y):
        mask = support & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
        return mask, blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy())

    r3_mask, r3_blind = blind(obs["R3"])
    plan = dict(R0=("R0", None), R1=("R1", None), R2b=("R2b", None), Rsat=("Rsat", None),
                R3_fixed=("R3", FLOOR), R3_blind=("R3", "blind"),
                R2b_at_R3sigma=("R2b", max(r3_blind, FLOOR)))  # fmt: skip
    if check:
        realised = float((obs["R3"] - obs["R2b"])[:, support].square().mean().sqrt())
        plan |= dict(R4_blind=("R4", "blind"), R3_oracle=("R3", realised))
    rows, tensors = {}, {}
    for name in [r for r in plan if r in rungs or (check and r in ("R4_blind", "R3_oracle"))]:
        src, how = plan[name]
        y = obs[src].float()
        mask, b = blind(y)
        sigma = max(b, FLOOR) if how in (None, "blind") else float(how)
        yd = y.to(dev)
        res = restore_pnp(yd, op.forward, op.adjoint,
                          lambda z, s: gamma_denoise(dru, z, s, sigma_map=False),
                          noise_sigma=sigma, stages=8, cg_steps=1500, rtol=1e-6,
                          mask=mask.to(dev)[None].expand_as(yd).contiguous())  # fmt: skip
        d = res.image.cpu()
        gd = gyrodeblur.predict(gdn, yd, field).cpu()
        conv = all(s.converged for s in res.solves)
        rows[name] = dict(sigma=sigma, blind_sigma=b, converged=conv,
                          dpir=measures(d, x, scopes), gdn=measures(gd, x, scopes))  # fmt: skip
        tensors[name] = dict(dpir=d.half(), gdn=gd.half())
        print(f"CROP {case} {name} dpir {rows[name]['dpir']['score']['psnr_unclipped']:.2f} "
              f"gdn {rows[name]['gdn']['score']['psnr_unclipped']:.2f} sigma {sigma:.4f}",
              flush=True)  # fmt: skip
    score = scopes["score"]
    highlight = float((im["sat"].amax(0) > 0)[score].float().mean()) >= 0.001
    meta = dict(case=case, group=item["group"], highlight=highlight,
                fg_fraction=float(scopes["fg"].sum() / score.sum()))  # fmt: skip
    return dict(meta, rows=rows), tensors


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--cases", type=int, nargs="*")
    a.add_argument("--rungs", nargs="*", default=list(RUNGS))
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    assert ROOT.parts[-2:] == ("repo-data", "GyroBlur-Synth")  # not the dev150 pack
    crops = json.loads(CROPS.read_text())["crops"]
    if args.cases:
        crops = [c for c in crops if c["case"] in args.cases]
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    stream, mats = hprime.stream(ROOT), rsblur.matrices()
    with open(out / "rows.jsonl", "a") as fh:
        for item in crops:
            if (out / f"{item['case']}.pt").exists():
                continue
            rec, tensors = run_crop(item, dev, dru, gdn, stream, mats, args.rungs, args.check)
            path = out / f"{item['case']}.pt"
            torch.save(tensors, path)
            Path(f"{path}.sha256").write_text(sha256(path) + "\n")
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print("B1B_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
