#!/usr/bin/env python3
"""019 §77m: what the spatially varying H is worth over one global PSF (TRAIN only, CPU).

Per crop, y = H·x with the exact gyro H (as E1 rung i) and y + N(0, 0.005²) (rung ii). The same
8-stage restorer (s73_b2.restore "baseline", E1's current8) is run with three operators:
  exact    MotionBlur (the paper's H)
  psf_v0   version_0 global PSF: displacement histogram pooled over a 50×50 grid ±200 px around
           the crop centre, legacy 65-bin convention (histogram_psf legacy_bins=True), applied as a
           zero-boundary convolution (KernelBlur)  ← primary contrast exact − psf_v0
  psf_unit the same histogram with unit-pixel bins (secondary)
All arms share y, the data mask (exact support ∧ PSF interior ∧ ¬light_y) and one blind σ.
Scored on E1's §68 central-192 scope, display PSNR primary.

  prepare  seeded crop selection (8 TRAIN scene blocks × 4 ids, gyro-only crop boxes) → crops.json
  run      rows.jsonl (resumable)
  stats    paired cluster bootstrap by block (10k, rng 0) → claims.json

    python examples/s77m_psf.py prepare --out DIR
    python examples/s77m_psf.py run --out DIR [--limit N]
    python examples/s77m_psf.py stats --out DIR
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s77_e1 import SSD_ROOT, C, crop_box, geometry, load_png, psnr, save, split_stream  # noqa: E402

SEED, BLOCKS, PER_BLOCK, SIGMA = 770, 8, 4, 0.005
ARMS = ("exact", "psf_v0", "psf_unit")


def prepare(args):
    from s_dev_split import segments

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stream = split_stream(SSD_ROOT, "train")
    starts = stream[0]
    label, _ = segments(starts)
    by_block = {}
    images = {int(p.stem) for p in (SSD_ROOT / "train/sharp").glob("[0-9]*.png")}
    for i in range(1, len(starts) + 1):
        if i not in images:  # the SSD holds sharp frames for ids 1..5500 only
            continue
        by_block.setdefault(label[starts[i - 1]], []).append(i)
    rng = np.random.default_rng(SEED)
    eligible = sorted(b for b, ids in by_block.items() if len(ids) >= 2 * PER_BLOCK)
    crops = []
    for b in rng.permutation(eligible):
        ids, kept = list(rng.permutation(by_block[int(b)])), []
        for case in ids:
            box = crop_box(int(case), stream)
            if box is not None:
                kept.append(dict(case=int(case), block=int(b), box=list(box)))
            if len(kept) == PER_BLOCK:
                break
        if len(kept) == PER_BLOCK:
            crops += kept
        if len(crops) == BLOCKS * PER_BLOCK:
            break
    save(dict(seed=SEED, split="train", crops=crops), out / "crops.json")
    print("PREPARED", len(crops), "crops in", len({c["block"] for c in crops}), "blocks")


def deviation(h):
    """Within-crop spread: per 9×9 grid point, max over poses of |d_p(u) − d_p(centre)|."""
    from gyrorestore.hprime import sampled

    q = sampled(h, C, 9).numpy()  # P × 2 × 81, grid in hprime.sampled's (row-major) order
    ys, xs = np.meshgrid(*[np.linspace(0, C - 1, 9)] * 2, indexing="ij")
    d = q - np.stack((xs.ravel(), ys.ravel()))[None]
    dev = np.linalg.norm(d - d[:, :, 40:41], axis=1).max(0)
    path = np.linalg.norm(np.diff(q[:, :, 40], axis=0), axis=1).sum()
    return dict(max=float(dev.max()), median=float(np.median(dev)), centre_path=float(path))


def one(item, dru, stream):
    from s68_controls import masks
    from s73_b2 import restore
    from s_fair_eval import light_y

    from gyrorestore import hprime
    from gyrorestore.histogram_psf import KernelBlur, histogram_psf
    from gyrorestore.operator import MotionBlur

    case, (top, left) = item["case"], item["box"]
    x = load_png(SSD_ROOT / f"train/sharp/{case:06d}.png")[:, top : top + C, left : left + C]
    x = x.contiguous()
    h, w = hprime.poses(geometry(case, (top, left), stream))
    exact = MotionBlur(h.float(), w.float(), (C, C), cache_entries=50_000_000)
    clean = MotionBlur(h.double(), w.double(), (C, C), cache_entries=0).forward(x.double()).float()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(case)) * SIGMA
    ops, kinfo = {"exact": exact}, {}
    for arm, legacy in (("psf_v0", True), ("psf_unit", False)):
        k, info = histogram_psf(h, w, (C, C), legacy_bins=legacy)
        ops[arm], kinfo[arm] = KernelBlur(k.float(), (C, C)), info
    common = exact.mask & ops["psf_v0"].mask & ops["psf_unit"].mask
    scope = masks(x, exact.mask)["score"]
    assert bool(scope.any()) and bool((scope <= common).all()), "score scope must lie in the mask"
    row = dict(case=case, block=item["block"], box=[top, left], kernel=kinfo, traj=deviation(h))
    m = common[None].expand_as(x)
    for arm in ("psf_v0", "psf_unit"):  # model residual of the global PSF on the data mask
        e = (clean - ops[arm].forward(x)) * m
        row[f"rel_residual_{arm}"] = float(e.norm() / ((clean - x) * m).norm())
    light = torch.from_numpy(light_y(clean.permute(1, 2, 0)))
    row["light_px"] = int((light & common).sum())
    for rung, y in (("none", clean), ("g005", clean + noise * exact.mask)):
        row[rung] = {}
        for arm in ARMS:
            t0 = time.time()
            res, info = restore(y, ops[arm], dru, common, "baseline", "box5")
            row[rung][arm] = dict(
                disp=psnr(res.image, x, scope, True), lin=psnr(res.image, x, scope, False),
                sigma=info["sigma"], unconverged=sum(not s.converged for s in res.solves),
                iters=[s.iterations for s in res.solves], seconds=round(time.time() - t0, 1),
            )  # fmt: skip
    return row


def run(args):
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet

    torch.manual_seed(0)
    out = Path(args.out)
    crops = json.loads((out / "crops.json").read_text())["crops"]
    dru = load_drunet(Path(args.drunet), expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=torch.device("cpu"))  # fmt: skip
    stream = split_stream(SSD_ROOT, "train")
    path = out / "rows.jsonl"
    done = (
        {json.loads(r)["case"] for r in path.read_text().splitlines()} if path.exists() else set()
    )
    todo = [c for c in crops if c["case"] not in done][: args.limit]
    with open(path, "a") as fh:
        for item in todo:
            row = one(item, dru, stream)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], flush=True)
    print("RUN_COMPLETE", len(done) + len(todo), "of", len(crops))


def stats(args):
    from s_fair_eval import cluster_bootstrap

    out = Path(args.out)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    blocks = [r["block"] for r in rows]
    res = dict(n=len(rows), blocks=len(set(blocks)))
    for rung in ("none", "g005"):
        for arm in ("psf_v0", "psf_unit"):
            for kind in ("disp", "lin"):
                d = [r[rung]["exact"][kind] - r[rung][arm][kind] for r in rows]
                res[f"{rung}_exact_minus_{arm}_{kind}"] = dict(
                    mean=float(np.mean(d)), median=float(np.median(d)),
                    ci=cluster_bootstrap(d, blocks), wins=int(sum(v > 0 for v in d)),
                )  # fmt: skip
        res[f"{rung}_unconverged"] = sum(r[rung][a]["unconverged"] for r in rows for a in ARMS)
        res[f"{rung}_mean_disp"] = {a: float(np.mean([r[rung][a]["disp"] for r in rows]))
                                    for a in ARMS}  # fmt: skip
    for arm in ("psf_v0", "psf_unit"):
        v = [r[f"rel_residual_{arm}"] for r in rows]
        res[f"rel_residual_{arm}"] = dict(median=float(np.median(v)), max=float(np.max(v)))
    for key in ("max", "median", "centre_path"):
        res[f"traj_{key}_px"] = dict(
            median=float(np.median([r["traj"][key] for r in rows])),
            max=float(np.max([r["traj"][key] for r in rows])),
        )
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["prepare", "run", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--limit", type=int)
    a.add_argument("--drunet", default="../weights/drunet_color.pth")
    args = a.parse_args()
    {"prepare": prepare, "run": run, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
