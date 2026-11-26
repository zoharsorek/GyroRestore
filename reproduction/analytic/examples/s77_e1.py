#!/usr/bin/env python3
"""019 §77 E1 (SEALED S-test, run once): the 8-stage chain vs GyroDeblurNet when y = H·x is
consistent, plus the standard benchmark in the same pass.

Per test id: a 384² crop box from gyro only (centre, shifted minimally in 16-px steps until the
central 192² lies inside the crop operator's support; none → excluded and counted). Scored on the
§68 scope (s68_controls.masks "score"), B6 display encoding primary, linear descriptive.

  rungs  (i) none: y = H·x   (ii) g005: + Gaussian σ 0.005   (iii) pg: rsblur, sat mask 0, noise
         ours = current8; GDN on gdn_field(H) (exact) AND on the B6-fair field (native_field);
         descriptive: current8 with the per-pixel noise map (restore mode "a") on pg
  STD    the dataset's own test avg_blur (official input): ours = current8 on the crop with our H;
         GDN full frame on the B6-fair field (primary) and on the exact field; descriptive: GDN on
         the official camera_motion_field for ids ≡ 0 (mod 5); outputs cropped to the box

  prepare  (Mac, gyro and index files only, no pixels) blocks.json, crops.json, ids_<i>of<n>.txt
  run      (VM) rows_<i>of<n>.jsonl for the ids of part i
  stats    paired cluster bootstrap by block (10k, rng 0) → claims.json

    python examples/s77_e1.py prepare --out DIR --parts N
    python examples/s77_e1.py run --root DATA --prep DIR --out DIR --part i/n [--device cuda]
    python examples/s77_e1.py stats --prep DIR --out DIR
"""

import os
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

SSD_ROOT = Path(os.environ.get("GYROBLUR_SYNTH", "."))
FULL, C, STEP = (720, 1280), 384, 16
RUNGS = ("none", "g005", "pg")
OFFICIAL_EVERY = 5


def split_stream(root, split):
    """hprime.stream for either split (hprime.py is hash-pinned by the s32 evaluation)."""
    root = Path(root)
    starts = [
        int(x)
        for x in (root / f"{split}/GyroBlur-Synth_{split}_starting_point.txt").read_text().split()
    ]
    rows = [r.split() for r in (root / f"gyro_{split}.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    return starts, (times, np.array([[float(v) for v in r[1:]] for r in rows]))  # fmt: skip


def geometry(case, box, stream, exact=True, count=81):
    from gyrorestore import hprime
    from gyrorestore.benchmark import K
    from gyrorestore.perturb import Perturbation

    g = hprime.geometry(case, 0, Perturbation(), box, count, *stream, K)
    if exact:
        g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    return g


def operator(case, box, stream, shape=(C, C), device="cpu"):
    from gyrorestore import hprime
    from gyrorestore.operator import MotionBlur

    h, w = hprime.poses(geometry(case, box, stream))
    kw = dict(cache_entries=50_000_000, gather_adjoint=False) if device != "cpu" else {}
    return MotionBlur(h.float().to(device), w.float().to(device), shape, **kw)


def candidates():
    """Boxes on a 16-px grid centred on the frame centre (even offsets: GDN's half-res field)."""
    top0, left0 = (FULL[0] - C) // 2, (FULL[1] - C) // 2
    tops = [t for t in range(top0 % STEP, FULL[0] - C + 1, STEP)]
    lefts = [lf for lf in range(left0 % STEP, FULL[1] - C + 1, STEP)]
    out = []
    for top in tops:
        for left in lefts:
            dy, dx = top - top0, left - left0
            out.append((max(abs(dy), abs(dx)), abs(dy) + abs(dx), dy, dx, top, left))
    return [(top, left) for *_, top, left in sorted(out)]


def crop_box(case, stream):
    from gyrorestore import hprime
    from gyrorestore.operator import MotionBlur

    for top, left in candidates():
        h, w = hprime.poses(geometry(case, (top, left), stream))
        op = MotionBlur(h.float(), w.float(), (C, C), cache_entries=0)
        if bool(op.mask[96:288, 96:288].all()):
            return top, left
    return None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(obj, path):
    path = Path(path)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(f"{sha256(path)}  {path.name}\n")  # shasum -c format


def prepare(args):
    from s_dev_split import segments

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stream = split_stream(Path(args.root) if args.root else SSD_ROOT, args.split)
    starts = stream[0]
    label, count = segments(starts)
    ids = [int(v) for v in args.ids.split(",")] if args.ids else list(range(1, len(starts) + 1))
    save(dict(blocks={i: label[starts[i - 1]] for i in ids}, n_blocks=count), out / "blocks.json")
    boxes = {}
    for i in ids:
        boxes[i] = crop_box(i, stream)
        if i % 40 == 0:
            print("CROPS", i, flush=True)
    kept = [i for i in ids if boxes[i] is not None]
    save(dict(boxes=boxes, excluded=[i for i in ids if boxes[i] is None]), out / "crops.json")
    n = args.parts
    for p in range(n):
        Path(out / f"ids_{p}of{n}.txt").write_text("\n".join(str(i) for i in kept[p::n]) + "\n")
    print("PREPARED kept", len(kept), "excluded", len(ids) - len(kept), "blocks", count)


def load_png(path):
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(a).permute(2, 0, 1).contiguous()


def psnr(x, ref, mask, encode):
    if encode:
        x, ref = (((v.clamp(0, 1) ** (1 / 2.2)) * 255).floor() / 255 for v in (x, ref))
    err = (x.double() - ref.double()).square().mean(0)[mask]
    return float(10 * torch.log10(1 / err.mean()))


def one(case, box, *, dev, dru, gdn, mats, root, stream, split):
    """All arms for one test id; returns its row."""
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s73_b2 import restore
    from s77_sweep import pg_observe

    from gyrorestore import gyrodeblur, hprime, kernel_set, rsblur
    from gyrorestore.operator import MotionBlur

    top, left = box
    sharp = load_png(root / f"{split}/sharp/{case:06d}.png")
    x = sharp[:, top : top + C, left : left + C].contiguous()
    op = operator(case, box, stream, device=str(dev))
    scope = masks(x, op.mask.cpu())["score"]

    def score(img):
        return dict(disp=psnr(img, x, scope, True), lin=psnr(img, x, scope, False))

    def cut(img):
        return img[:, top : top + C, left : left + C].cpu()

    def ours(y, mode="baseline"):
        res, _ = restore(y, op, dru, op.mask.cpu(), mode, "box5")
        return score(res.image.cpu()), all(s.converged for s in res.solves)

    exact = gdn_field(op, (C, C)).to(dev)
    fair = kernel_set.native_field(geometry(case, box, stream, exact=False), case, top, left, C)
    fair = fair.float().to(dev)
    h64, w64 = hprime.poses(geometry(case, box, stream))
    op64 = MotionBlur(h64.double(), w64.double(), (C, C), cache_entries=0)
    hx = op64.forward(x.double()).float()  # CPU float64: y identical on any machine (§77 parity)
    draw = rsblur.sample(np.random.default_rng(case))
    noise = torch.randn(hx.shape, generator=torch.Generator().manual_seed(case))
    ys = dict(none=hx, g005=hx + 0.005 * noise, pg=pg_observe(hx, draw, mats, case + 1))
    row = dict(id=case, box=[top, left])
    for rung, y in ys.items():
        yd = y.float().to(dev)
        o, conv = ours(yd)
        row[rung] = dict(ours=o, converged=conv,
                         gdn_exact=score(gyrodeblur.predict(gdn, yd, exact).cpu()),
                         gdn_fair=score(gyrodeblur.predict(gdn, yd, fair).cpu()))  # fmt: skip
        if rung == "pg":
            row[rung]["ours_noise_map"] = ours(yd, "a")[0]
    blur = load_png(root / f"{split}/avg_blur/{case:06d}.png")
    o, conv = ours(blur[:, top : top + C, left : left + C].contiguous().to(dev))
    h_full, _ = hprime.poses(geometry(case, (0, 0), stream))
    full_exact = gdn_field(SimpleNamespace(homographies=h_full), FULL).to(dev)
    full_fair = kernel_set.native_field(geometry(case, (0, 0), stream, exact=False), case, 0, 0,
                                        FULL).float().to(dev)  # fmt: skip
    bd = blur.to(dev)
    std = dict(ours=o, converged=conv,
               gdn_fair=score(cut(gyrodeblur.predict(gdn, bd, full_fair))),
               gdn_exact=score(cut(gyrodeblur.predict(gdn, bd, full_exact))))  # fmt: skip
    if case % OFFICIAL_EVERY == 0:
        cmf = np.load(root / f"{split}/camera_motion_field/{case:06d}.npy")
        f = torch.from_numpy(cmf.transpose(2, 0, 1).copy()).float().to(dev)
        std["gdn_official"] = score(cut(gyrodeblur.predict(gdn, bd, f)))
    row["std"] = std
    return row


def run(args):
    from gyrorestore import gyrodeblur, rsblur
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet

    dev = torch.device(args.device)
    dru = load_drunet(Path(args.drunet), expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=dev)  # fmt: skip
    gdn = gyrodeblur.load_network(Path(args.gdn), device=args.device)
    mats = rsblur.matrices()
    root, prep, out = Path(args.root), Path(args.prep), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stream = split_stream(root, args.split)
    boxes = json.loads((prep / "crops.json").read_text())["boxes"]
    i, n = args.part.split("/")
    ids = [int(v) for v in (prep / f"ids_{i}of{n}.txt").read_text().split()]
    rows = out / f"rows_{i}of{n}.jsonl"
    done = {json.loads(r)["id"] for r in rows.read_text().splitlines()} if rows.exists() else set()
    ctx = dict(dev=dev, dru=dru, gdn=gdn, mats=mats, root=root, stream=stream, split=args.split)
    for k, case in enumerate(ids):
        if case in done:
            continue
        row = one(case, tuple(boxes[str(case)]), **ctx)
        with rows.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        d = " ".join(
            f"{r} {row[r]['ours']['disp'] - row[r]['gdn_exact']['disp']:+.2f}" for r in RUNGS
        )
        print(f"PROGRESS {k + 1}/{len(ids)} id {case} {d}", flush=True)
    print("RUN_DONE", flush=True)


def stats(args):
    from s_fair_eval import cluster_bootstrap

    prep, out = Path(args.prep), Path(args.out)
    blocks = json.loads((prep / "blocks.json").read_text())["blocks"]
    rows = [json.loads(line) for p in sorted(out.glob("rows_*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    expected = set(json.loads((prep / "crops.json").read_text())["boxes"])
    if len(rows) != len(expected) or {str(r["id"]) for r in rows} != expected:
        raise ValueError("Score rows must cover each prepared crop exactly once.")
    rows.sort(key=lambda r: r["id"])
    clusters = np.array([blocks[str(r["id"])] for r in rows])
    res = dict(n=len(rows), excluded=json.loads((prep / "crops.json").read_text())["excluded"])

    def ci(delta, cl):
        """Image-weighted mean, blocks resampled; sensitivity rows (§77 auditor): block-level
        two-sided sign test on block means, and the CI without the largest block."""
        from scipy.stats import binomtest

        delta, cl = np.asarray(delta), np.asarray(cl)
        lo, hi = cluster_bootstrap(delta, cl)
        means = [float(delta[cl == b].mean()) for b in sorted(set(cl.tolist()))]
        pos = sum(m > 0 for m in means)
        big = max(set(cl.tolist()), key=lambda b: int((cl == b).sum()))
        keep = cl != big
        if not keep.any():  # a single block (e.g. a small subset): no leave-out row
            keep = None
        lo2, hi2 = cluster_bootstrap(delta[keep], cl[keep]) if keep is not None else (None, None)
        return dict(mean=float(delta.mean()), median=float(np.median(delta)), ci=[lo, hi],
                    wins=int((delta > 0).sum()), n=len(delta),
                    block_sign=dict(positive=pos, blocks=len(means),
                                    p=float(binomtest(pos, len(means)).pvalue)),
                    without_largest_block=None if keep is None else dict(
                        block=int(big), mean=float(delta[keep].mean()), ci=[lo2, hi2],
                        n=int(keep.sum())))  # fmt: skip

    for rung in RUNGS:
        r = {}
        for unit in ("disp", "lin"):
            ours = [x[rung]["ours"][unit] for x in rows]
            for arm in ("gdn_exact", "gdn_fair"):
                d = [o - x[rung][arm][unit] for o, x in zip(ours, rows, strict=True)]
                r[f"ours_minus_{arm}_{unit}"] = ci(d, clusters)
            r[f"gdn_exact_minus_fair_{unit}"] = ci(
                [x[rung]["gdn_exact"][unit] - x[rung]["gdn_fair"][unit] for x in rows], clusters
            )
        r["C1_holds"] = all(
            r[f"ours_minus_{a}_disp"]["ci"][0] > 0 for a in ("gdn_exact", "gdn_fair")
        )
        r["unconverged"] = sum(not x[rung]["converged"] for x in rows)
        res[rung] = r
    # descriptive, added after the first stats pass (019 §77 E1 result): the pre-registered
    # noise-map rows on (iii); not a claim arm
    res["pg"]["descriptive_noise_map"] = {
        f"{name}_disp": ci(
            [x["pg"]["ours_noise_map"]["disp"] - x["pg"][ref]["disp"] for x in rows], clusters
        )  # fmt: skip
        for name, ref in (
            ("noise_map_minus_gdn_fair", "gdn_fair"),
            ("noise_map_minus_ours", "ours"),
        )  # fmt: skip
    }
    std = {}
    for unit in ("disp", "lin"):
        for arm in ("gdn_fair", "gdn_exact"):
            std[f"ours_minus_{arm}_{unit}"] = ci([x["std"]["ours"][unit] - x["std"][arm][unit]
                                                  for x in rows], clusters)  # fmt: skip
        sub = [x for x in rows if "gdn_official" in x["std"]]
        std[f"ours_minus_gdn_official_{unit}"] = ci(
            [x["std"]["ours"][unit] - x["std"]["gdn_official"][unit] for x in sub],
            np.array([blocks[str(x["id"])] for x in sub]),
        )
    res["std"] = std
    save(res, out / "claims.json")
    print("CLAIMS", json.dumps({r: res[r]["C1_holds"] for r in RUNGS}), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["prepare", "run", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--prep")
    a.add_argument("--root")
    a.add_argument("--parts", type=int, default=4)
    a.add_argument("--part", default="0/1")
    a.add_argument("--device", default="cpu")
    a.add_argument("--split", default="test", help="train: smoke on dev ids only (no test data)")
    a.add_argument("--ids", default="", help="prepare: these ids only (smoke)")
    a.add_argument("--drunet", default="../weights/drunet_color.pth")
    a.add_argument("--gdn", default="../weights/gdn_synth_epoch300.pt")
    args = a.parse_args()
    {"prepare": prepare, "run": run, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
