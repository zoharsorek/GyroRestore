#!/usr/bin/env python3
"""019 §77m-b: split §77m's exact − global-PSF gap into spatial variation, pooling and sub-pixel
placement (TRAIN only, CPU, the same 32 crops, y, noise and restorer as §77m).

Kernel arms, all at the radius of §77m's unit-bin PSF so every PSF arm has the same interior and the
common mask (exact support ∧ PSF interior) equals §77m's:
  psf_v0, psf_unit   §77m's arms, recomputed in this run (reproducibility check vs §77m rows)
  centre_bilinear    the exact h's displacement at the crop centre, bilinear-splatted with the
                     trapezoid masses and the same anchor: H itself at the centre pixel
  pool_bilinear      the ±200 px 50×50 pool of psf_unit, bilinear instead of nearest-bin
Contrasts: exact − centre_bilinear (spatial variation, primary), pool_bilinear − psf_unit (sub-pixel
placement), centre_bilinear − pool_bilinear (pooling).

    python examples/s77mb_psf.py run --out DIR [--crops S77M_DIR/crops.json] [--case N] [--limit N]
    python examples/s77mb_psf.py stats --out DIR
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

SIGMA = 0.005
ARMS = ("exact", "psf_v0", "psf_unit", "centre_bilinear", "pool_bilinear")
S77M = Path(__file__).resolve().parents[2] / "records/s77m-psf"
CONTRASTS = {  # name: (a, b) → a − b
    "spatial": ("exact", "centre_bilinear"),
    "subpixel": ("pool_bilinear", "psf_unit"),
    "pooling": ("centre_bilinear", "pool_bilinear"),
    "exact_minus_v0": ("exact", "psf_v0"),
    "exact_minus_unit": ("exact", "psf_unit"),
}


def bilinear_psf(h, masses, radius, points):
    """histogram_psf's convention (offset = −sampling displacement, trapezoid masses, no recentring)
    with each displacement's mass split bilinearly over its 4 neighbouring kernel pixels."""
    hs = h.detach().cpu().double().numpy()
    q = hs @ points
    d = -(q[:, :2] / q[:, 2:] - points[:2])  # P × 2 × G
    w = np.broadcast_to(masses.detach().cpu().double().numpy()[:, None], d[:, 0].shape).ravel()
    dx, dy = d[:, 0].ravel() + radius, d[:, 1].ravel() + radius
    x0, y0 = np.floor(dx).astype(int), np.floor(dy).astype(int)
    fx, fy = dx - x0, dy - y0
    assert x0.min() >= 0 and y0.min() >= 0 and max(x0.max(), y0.max()) + 1 <= 2 * radius
    k = np.zeros((2 * radius + 1,) * 2)
    for oy, ox, f in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx),
                      (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):  # fmt: skip
        np.add.at(k, (y0 + oy, x0 + ox), w * f)
    assert np.isclose(k.sum(), w.sum())
    return torch.from_numpy(k / k.sum())


def grid_points(grid=50):
    """histogram_psf's pooling grid over the C×C crop (±200 px around C//2)."""
    yy, xx = np.meshgrid(*[np.linspace(C // 2 - 200, C // 2 + 200, grid)] * 2, indexing="ij")
    return np.stack((xx.ravel(), yy.ravel(), np.ones(xx.size)))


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
    kernels = {}
    for arm, legacy in (("psf_v0", True), ("psf_unit", False)):
        kernels[arm], info = histogram_psf(h, w, (C, C), legacy_bins=legacy)
    radius = info["radius"]  # psf_unit's; both new kernels share it, so all PSF interiors agree
    centre = np.array([[C // 2], [C // 2], [1.0]])
    kernels["centre_bilinear"] = bilinear_psf(h, w, radius, centre)
    kernels["pool_bilinear"] = bilinear_psf(h, w, radius, grid_points())
    ops = {"exact": exact} | {a: KernelBlur(k.float(), (C, C)) for a, k in kernels.items()}
    common = exact.mask.clone()
    for a in kernels:
        common &= ops[a].mask
    scope = masks(x, exact.mask)["score"]
    assert bool(scope.any()) and bool((scope <= common).all()), "score scope must lie in the mask"
    # check: the centre kernel is H at the centre pixel (up to float32 convolution)
    yc = KernelBlur(kernels["centre_bilinear"], (C, C)).forward(x.double())
    centre_err = float((yc - clean.double())[:, C // 2, C // 2].abs().max())
    assert centre_err < 1e-4, f"centre kernel disagrees with H at the centre: {centre_err}"
    row = dict(case=case, block=item["block"], box=[top, left], radius=radius,
               centre_err=centre_err, common_px=int(common.sum()))  # fmt: skip
    m = common[None].expand_as(x)
    for arm in kernels:
        e = (clean - ops[arm].forward(x)) * m
        row[f"rel_residual_{arm}"] = float(e.norm() / ((clean - x) * m).norm())
    row["light_px"] = int((torch.from_numpy(light_y(clean.permute(1, 2, 0))) & common).sum())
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
    out.mkdir(parents=True, exist_ok=True)
    stream = split_stream(SSD_ROOT, "train")
    if args.case:  # smoke on a crop outside the set
        crops = [dict(case=args.case, block=-1, box=list(crop_box(args.case, stream)))]
    else:
        crops = json.loads(Path(args.crops).read_text())["crops"]
    dru = load_drunet(Path(args.drunet), expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=torch.device("cpu"))  # fmt: skip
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
        for name, (a, b) in CONTRASTS.items():
            for kind in ("disp", "lin"):
                d = [r[rung][a][kind] - r[rung][b][kind] for r in rows]
                per_block = {k: np.mean([v for v, bk in zip(d, blocks, strict=True) if bk == k])
                             for k in set(blocks)}  # fmt: skip
                res[f"{rung}_{name}_{kind}"] = dict(
                    mean=float(np.mean(d)), median=float(np.median(d)),
                    ci=cluster_bootstrap(d, blocks), wins=int(sum(v > 0 for v in d)),
                    blocks_positive=int(sum(v > 0 for v in per_block.values())),
                )  # fmt: skip
        res[f"{rung}_unconverged"] = sum(r[rung][a]["unconverged"] for r in rows for a in ARMS)
        res[f"{rung}_mean_disp"] = {a: float(np.mean([r[rung][a]["disp"] for r in rows]))
                                    for a in ARMS}  # fmt: skip
    for arm in ARMS[1:]:
        v = [r[f"rel_residual_{arm}"] for r in rows]
        res[f"rel_residual_{arm}"] = dict(median=float(np.median(v)), max=float(np.max(v)))
    res["centre_err_max"] = max(r["centre_err"] for r in rows)
    s77m = S77M / "rows.jsonl"  # reproducibility of the recomputed §77m arms
    if s77m.exists():
        old = {r["case"]: r for r in map(json.loads, s77m.read_text().splitlines())}
        res["repro_max_abs_db"] = max(
            abs(r[g][a]["disp"] - old[r["case"]][g][a]["disp"])
            for r in rows if r["case"] in old
            for g in ("none", "g005") for a in ("exact", "psf_v0", "psf_unit")
        )  # fmt: skip
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["run", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--crops", default=str(S77M / "crops.json"))
    a.add_argument("--case", type=int)
    a.add_argument("--limit", type=int)
    a.add_argument("--drunet", default="../weights/drunet_color.pth")
    args = a.parse_args()
    {"run": run, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
