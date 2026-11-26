#!/usr/bin/env python3
"""019 §77 E2: crossover map. Where does GyroDeblurNet overtake our 8-stage chain as the operator
error and the noise grow? Dev only (B1b crops GDN saw in training; conservative for us), no gate.

y is always made with the TRUE H; both methods get the SAME erroneous H (GDN: its field). H errors:
trajectory scale s about the mid pose (§75a) and exposure-timing offset Δt (hprime t_d). Noise rows:
none, Gaussian σ 0.005 / 0.01 (seed = case), PG = rsblur.synthesize with sat mask 0 (GDN's training
noise, draw = default_rng(case)). Descriptive: saturation on / dataset blur (objects) at exact H;
GDN on the B6-fair field at exact H, per noise row.

  pack   (Mac, reads the SSD) crops, every H variant, the B6-fair field → pack.pt
  run    (VM or CPU) current8 + GDN per cell → rows.jsonl (+ outputs); --part i/n, --cells
  stats  rows.jsonl → map.json

    python examples/s77_sweep.py pack --out DIR
    python examples/s77_sweep.py run --pack PACK --out DIR [--device cuda] [--part 0/2] [--cells ..]
    python examples/s77_sweep.py stats --out DIR
"""

import argparse
import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

S76B = [1479, 1487, 2719, 3082, 3791, 3807, 3808, 4310]
S75A = [1968, 2476, 2691, 2710, 2717, 4194, 4487]
SHAPE = (384, 384)
SCALES = (1.00, 1.02, 1.05, 1.10, 1.15, 1.20)
OFFSETS_MS = (1, 2, 4, 8)
NOISES = ("none", "g005", "g010", "pg")
EXTRA = ("sat", "objects")  # exact H, no noise, descriptive


def h_names():
    return [f"s{s:.2f}" for s in SCALES] + [f"t{t}ms" for t in OFFSETS_MS]


def cells():
    out = [(h, n, "y") for h in h_names() for n in NOISES]
    out += [("s1.00", "none", e) for e in EXTRA]
    return [f"{h}|{n}|{k}" for h, n, k in out]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(obj, path):
    path = Path(path)
    if path.suffix == ".pt":
        torch.save(obj, path)
    else:
        path.write_text(json.dumps(obj, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")


def pick_crops():
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s75a_nullband import BENCH

    used = set(B1B_SEEN) | set(S75A) | set(S76B)
    for line in (BENCH / "s73-b2/g1/rows.jsonl").read_text().splitlines():
        used.add(json.loads(line)["case"])
    for row in json.loads((BENCH / "s74-diag/validation.json").read_text())["rows"]:
        used.add(row["case"])
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in used]
    return sorted(crops, key=lambda c: c["case"])  # all remaining; order fixed, no draw


def pack(args):
    import s72_b1b as b1b
    from s75a_nullband import perturb

    from gyrorestore import hprime, kernel_set, rsblur
    from gyrorestore.perturb import Perturbation

    stream, mats = hprime.stream(b1b.ROOT), rsblur.matrices()
    crops = pick_crops()
    items = []
    for it in crops:
        case, top, left = it["case"], it["top"], it["left"]
        h, w, _, im = b1b.build(case, top, left, stream, mats)
        g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, b1b.K)
        g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
        hs = {}
        for s in SCALES:
            hs[f"s{s:.2f}"] = h.clone() if s == 1.0 else perturb_scale(h, s, perturb)
        for t in OFFSETS_MS:
            gt = replace(g, t_d=torch.tensor(t * 1e-3, dtype=torch.float64))
            hs[f"t{t}ms"] = hprime.poses(gt)[0]
        g_fair = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, b1b.K)
        fair = kernel_set.native_field(g_fair, case, top, left, 384)
        items.append(dict(case=case, top=top, left=left, X=im["X"], R1=im["R1"], sat=im["sat"],
                          w=w, h=hs, fair=fair))  # fmt: skip
        print("PACK", case, flush=True)
    save(dict(items=items, cells=cells()), Path(args.out) / "pack.pt")
    print("PACK_DONE", len(items), flush=True)


def perturb_scale(h, s, perturb):
    import s75a_nullband

    old = s75a_nullband.SCALE
    s75a_nullband.SCALE = s
    try:
        return perturb(h)
    finally:
        s75a_nullband.SCALE = old


def observe(item, kind, noise, op_true, mats):
    """y from the TRUE operator; noise and extras seeded by the case."""
    from gyrorestore import rsblur

    case = item["case"]
    x = item["X"].float()
    if kind == "objects":
        return item["R1"].float()
    from gyrorestore.operator import MotionBlur

    # float64 on the CPU: y must be identical on the Mac and the VM (§77 parity gate)
    op64 = MotionBlur(item["h"]["s1.00"].double(), item["w"].double(), SHAPE, cache_entries=0)
    hx = op64.forward(x.double()).float()
    draw = rsblur.sample(np.random.default_rng(case))
    if kind == "sat":
        return rsblur.synthesize(hx.permute(1, 2, 0), item["sat"].float().permute(1, 2, 0), draw,
                                 mats, noise=False).permute(2, 0, 1)  # fmt: skip
    gen = torch.Generator().manual_seed(case)
    if noise == "none":
        return hx
    if noise in ("g005", "g010"):
        sigma = 0.005 if noise == "g005" else 0.010
        return hx + sigma * torch.randn(hx.shape, generator=gen)
    return pg_observe(hx, draw, mats, case)


def pg_observe(hx, draw, mats, seed):
    """rsblur.synthesize's formula with sat mask 0 and noise on, but the shot and read draws come
    from numpy default_rng(seed): torch.poisson differs between arm64 and x86 (019 §77 parity
    amendment). C×H×W linear in → C×H×W linear out, float32."""
    ccm, lin2xyz, xyz2lin = (m.double() for m in mats)
    gains = torch.tensor([draw.gain_r, 1.0, draw.gain_b], dtype=torch.float64)
    x = torch.clip(hx.permute(1, 2, 0).double(), 0, 1)
    x = x @ lin2xyz @ torch.linalg.inv(ccm) / gains
    rng = np.random.default_rng(seed)
    lam = (x.clamp_min(0) / draw.shot).numpy()
    x = torch.from_numpy(rng.poisson(lam).astype(np.float64)) * draw.shot
    x = x + torch.from_numpy(rng.standard_normal(x.shape)) * np.sqrt(draw.read)
    x = torch.clip(x * gains, 0, 1)
    return torch.clip(x @ ccm @ xyz2lin, 0, 1).permute(2, 0, 1).float().contiguous()


def psnr(x, ref, mask, encode):
    if encode:
        x, ref = (((v.clamp(0, 1) ** (1 / 2.2)) * 255).floor() / 255 for v in (x, ref))
    err = (x.double() - ref.double()).square().mean(0)[mask]
    return float(10 * torch.log10(1 / err.mean()))


def run(args):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s73_b2 import restore

    from gyrorestore import gyrodeblur, rsblur
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet
    from gyrorestore.operator import MotionBlur

    dev = torch.device(args.device)
    dru = load_drunet(Path(args.drunet), expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=dev)  # fmt: skip
    gdn = gyrodeblur.load_network(Path(args.gdn), device=args.device)
    mats = rsblur.matrices()
    data = torch.load(args.pack, weights_only=False)
    want = args.cells.split(",") if args.cells else data["cells"]
    items = [
        it for it in data["items"] if not args.cases or str(it["case"]) in args.cases.split(",")
    ]
    i, n = (int(v) for v in args.part.split("/"))
    out = Path(args.out)
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    rows = out / f"rows_{i}of{n}.jsonl"
    done = set()
    if rows.exists():
        done = {(r["case"], r["cell"]) for r in map(json.loads, rows.read_text().splitlines())}
    jobs = [(it, c) for it in items for c in want]
    total = len(jobs)
    kw = dict(cache_entries=50_000_000, gather_adjoint=False)
    for k, (it, cell) in enumerate(jobs):
        if k % n != i or (it["case"], cell) in done:
            continue
        hname, noise, kind = cell.split("|")
        w = it["w"].float().to(dev)
        op_true = MotionBlur(it["h"]["s1.00"].float().to(dev), w, SHAPE, **kw)
        op = op_true if hname == "s1.00" else MotionBlur(it["h"][hname].float().to(dev), w, SHAPE,
                                                         **kw)  # fmt: skip
        y = observe(it, kind, noise, op_true, mats).float()
        res, info = restore(y.to(dev), op, dru, op.mask.cpu(), "baseline", "box5")
        ours = res.image.cpu()
        g = gyrodeblur.predict(gdn, y.to(dev), gdn_field(op, SHAPE).to(dev)).cpu()
        mask = masks(it["X"].float(), (op_true.mask & op.mask).cpu())["score"]  # §68 central 192
        x = it["X"].float()
        row = dict(case=it["case"], cell=cell, converged=all(s.converged for s in res.solves),
                   sigma=info["sigma"],
                   ours=dict(disp=psnr(ours, x, mask, True), lin=psnr(ours, x, mask, False)),
                   gdn=dict(disp=psnr(g, x, mask, True), lin=psnr(g, x, mask, False)))  # fmt: skip
        if hname == "s1.00" and kind == "y":  # reference: GDN on its B6-fair (noisy) field
            gf = gyrodeblur.predict(gdn, y.to(dev), it["fair"].float().to(dev)).cpu()
            row["gdn_fair"] = dict(disp=psnr(gf, x, mask, True), lin=psnr(gf, x, mask, False))
        name = f"{it['case']}_{cell.replace('|', '_')}.pt"
        rec = dict(ours=ours.half(), gdn=g.half())
        if args.save_y:
            rec["y"] = y
        torch.save(rec, out / "outputs" / name)
        with rows.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"PROGRESS {k + 1}/{total} {it['case']} {cell} d_disp "
              f"{row['ours']['disp'] - row['gdn']['disp']:+.2f}", flush=True)  # fmt: skip
    print("RUN_DONE", flush=True)


def stats(args):
    out = Path(args.out)
    rows = [json.loads(line) for p in sorted(out.glob("rows_*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    by = {}
    for r in rows:
        by.setdefault(r["cell"], []).append(r)
    cellmap = {}
    for cell, rs in by.items():
        d = [r["ours"]["disp"] - r["gdn"]["disp"] for r in rs]
        dl = [r["ours"]["lin"] - r["gdn"]["lin"] for r in rs]
        e = dict(n=len(rs), median_delta_disp=float(np.median(d)), wins=sum(v > 0 for v in d),
                 median_delta_lin=float(np.median(dl)),
                 unconverged=sum(not r["converged"] for r in rs))  # fmt: skip
        if "gdn_fair" in rs[0]:
            e["median_gdn_exact_minus_fair_disp"] = float(
                np.median([r["gdn"]["disp"] - r["gdn_fair"]["disp"] for r in rs])
            )
        cellmap[cell] = e
    cross = {}
    for noise in NOISES:
        for axis, names in (("scale", [f"s{s:.2f}" for s in SCALES]),
                            ("offset", ["s1.00"] + [f"t{t}ms" for t in OFFSETS_MS])):  # fmt: skip
            first = next((h for h in names if cellmap.get(f"{h}|{noise}|y", {})
                          .get("median_delta_disp", 1) < 0), None)  # fmt: skip
            cross[f"{noise}/{axis}"] = first
    save(dict(cells=cellmap, crossover_first_negative=cross, n_rows=len(rows)), out / "map.json")
    print("MAP", json.dumps(cross), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["pack", "run", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--pack")
    a.add_argument("--device", default="cpu")
    a.add_argument("--part", default="0/1")
    a.add_argument("--cells", default="")
    a.add_argument("--cases", default="")
    a.add_argument("--save-y", action="store_true", help="keep each cell's y (parity smokes)")
    a.add_argument("--drunet", default="../weights/drunet_color.pth")
    a.add_argument("--gdn", default="../weights/gdn_synth_epoch300.pt")
    args = a.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    random.seed(0)
    {"pack": pack, "run": run, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
