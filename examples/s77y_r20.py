#!/usr/bin/env python3
"""019 §77y amendment Y2: the R20 real scenes, labelled visual comparison (user, 19 Nov: "this is
where we saw the ghosting clearly"). Descriptive only: no rating, no NR metric, no reading rule.

Per scene (§70 inputs; their H, data_support mask and global real σ = 0.03, as §70's current8):
  y; C8 = §70's stored current8 output (eight_tight); PRL (§77y penalised RL + pretrained DRUNet)
  and RL5 (§77x plain RL ×5), computed; P0B = our §77p chain (s77r-robust/r20 p0b.png, blind σ);
  GDN = §70's cached output. Repro gate (auditor): on the first scene C8 is recomputed with the
  PRL settings and must match eight_tight within REPRO_MAX uint8 (user: reuse stored results).

    python examples/s77y_r20.py --out DIR [--device mps] [--limit N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

P0B = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s77r-robust/r20")
REPRO_MAX = 1  # max uint8 |Δ| of the recomputed C8 vs §70's stored eight_tight (auditor)


def main():
    from r_gyroblur_real import encode
    from s73_g2 import S70
    from s77t_hybrid import sidecar
    from s77u_page import build
    from s77u_rl import current8, save_images
    from s77x_rl_sweep import pnp_rl, pretrained
    from s77y_prl import pnp_prl

    from gyrorestore.operator import MotionBlur

    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    den = pretrained(dev)
    rows = []
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"][: args.limit]:
        t0 = time.time()
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y, sigma = d["y"].float(), float(d["sigma"])
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
        m3 = d["data_support"][None].expand_as(y).float().to(dev)
        yd = y.to(dev)
        stored = torch.load(S70 / scene / "outputs.pt", weights_only=True)["eight_tight"]
        with torch.no_grad():
            prl, its = pnp_prl(yd, op, m3, den, sigma)
            rl5 = pnp_rl(yd, op, m3, den, sigma, [5] * 8)
            repro = None
            if not rows:  # repro gate on the first scene only
                c8 = current8(yd, op, m3, den, sigma)
                repro = int(np.abs(encode(c8).astype(int) - encode(stored).astype(int)).max())
        save_images(out / "images" / scene, dict(y=y, C8=stored, PRL=prl, RL5=rl5))
        for name, src in (
            ("GDN", S70 / scene / "gdn_cached.png"),
            ("P0B", P0B / scene / "p0b.png"),
        ):
            Image.open(src).save(out / "images" / scene / f"{name}.png")
            sidecar(out / "images" / scene / f"{name}.png")
        rows.append(dict(case=scene, prl_iters=its, c8_repro_max_uint8=repro,
                         seconds=round(time.time() - t0, 1)))  # fmt: skip
        print("R20", scene, rows[-1], flush=True)
    path = out / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sidecar(path)
    columns = (
        ("y", "y: real (R20)"),
        ("C8", "CG + pretrained DRUNet"),
        ("PRL", "penalised RL + pretrained DRUNet"),
        ("RL5", "plain RL ×5 + pretrained"),
        ("P0B", "ours: CG + our DRUNet (§77p, blind σ; others σ 0.03)"),
        ("GDN", "GDN (cached)"),
    )
    worst = rows[0]["c8_repro_max_uint8"]
    note = "Inspection only: nothing (TOL, σ, schedule, arm) is tuned or chosen on R20."
    if worst > REPRO_MAX:  # auditor: fixed now, before any R20 output
        note += f" C8 recomputed, differs from §70 (max |Δ| {worst} > {REPRO_MAX} uint8)."
        print("C8_REPRO_FAIL", worst, flush=True)
    build(out, columns, "§77y R20: CG vs penalised RL (pretrained DRUNet), real", note)
    print("R20_DONE", flush=True)


if __name__ == "__main__":
    main()
