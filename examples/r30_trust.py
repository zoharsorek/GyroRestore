#!/usr/bin/env python3
"""019 §30 W: learned per-pixel data-term trust weight from stage-1 signals (DRUNet frozen).

samples  Per S train frame and draw (r27's perturbed H_used; y = S's own observation): one gB
         DPIR stage gives x_1 and r_1 = H x_1 − y. Stored (fp16): the 5 input maps, the target
         w* = σ²/(σ² + ē²), ē² = box3 of the channel mean of (clip(H_used x_sharp) − clean world)²,
         and the support. Shards with sha256 sidecars; resume skips valid shards.
train    RefineHead(5 channels); w = 1e-3 + (1 − 1e-3)·sigmoid(f + 4), zero-init last conv, so
         w ≈ 0.982 at step 0. MSE to w* on the support, 256² crops, batch 16, AdamW 1e-3 / wd 1e-4,
         cosine, seed 0; the LAST checkpoint ships. Every 200 steps: train and held-out loss and
         the clean held-out fraction w < 0.5 (gate 1).
weight   Pass 1 (one stage) → inputs → w; the caller runs the 8-stage gB pass with data_weight=w.

    python examples/r30_trust.py samples --split train|held --frames N --out DIR [--part i/n]
    python examples/r30_trust.py target-report --data DIR
    python examples/r30_trust.py train --data DIR --steps 2000 [--out CKPT]
    python examples/r30_trust.py check0
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from gamma_wrap import dpir  # noqa: E402
from head_cache import valid, write  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from s26_feasibility import box  # noqa: E402
from s26_feasibility2 import psf_length  # noqa: E402
from s_fair_eval import SHAPE, light_y, stream  # noqa: E402
from s_solver_check import DRUNET, ROOT  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.refine import SATURATED, RefineHead  # noqa: E402

ARCH = {
    "width": 16,
    "encoder": (1, 1, 2),
    "decoder": (1, 1, 1),
    "middle": 2,
    "channels": 5,
    "out_channels": 1,
}
FLOOR_W, BIAS = 1e-3, 4.0
CKPT = Path.home() / "thesis/weights/w30_pilot.pt"
SIGMA_STAR = Path("reports/s30/sigma_star.json")
P2_IDS, P2_SHA = (
    Path("reports/s30/p2_ids.json"),
    "7b1dc61b458d05277e364cc6f52b46e1094c016f00b2bfab19e4b9b31fab0090",
)


def p2_ids(split):
    """§30 P2 committed ids (examples/s30_ids.py): "fit", "held", or "train" in sample order."""
    from s30_ids import blob

    record = json.loads(P2_IDS.read_text())
    assert hashlib.sha256(blob(record)).hexdigest() == P2_SHA, "p2_ids.json changed"
    for name, banned in r27.excluded().items():
        assert not set(record[split]) & banned, name
    return record[split]


GRID = (10, 15, 20, 25, 35, 49, 70)  # start levels ×1/255 for the 1-D σ* fit


def inputs(y, x1, op, support, sigma):
    """5 × H × W: log(box3 r_1²/σ²), L·|∇y|, y luminance (display γ), support, saturation spread."""
    r2 = box((op.forward(x1) - y).square().mean(0).cpu().numpy().astype(np.float64))
    lum = y.mean(0).cpu().numpy().astype(np.float64)
    grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1)) / 8
    proxy = box(psf_length(op.homographies.cpu().double(), lum.shape) * grad)
    sat = (y >= SATURATED).any(0, keepdim=True).to(y.dtype)
    spread = (op.adjoint(sat.expand(3, -1, -1))[0] > 0).cpu().numpy()
    maps = [np.log(r2 / sigma**2 + 1e-6), proxy, np.clip(lum, 0, 1) ** (1 / 2.2), support, spread]
    return torch.from_numpy(np.stack(maps).astype(np.float32))


def stage1(y, op, support, dru):
    sigma = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR)
    x1, _ = dpir(y, op, support, dru, False, stages=1)
    return x1, sigma


def make_sample(case, draw, dru, starts, st, mats, device):
    p = perturb.sample(random.Random(f"r27-{case}-{draw}"), SHAPE[1], SHAPE[0])  # r27's draws
    noisy, ref = r27.observed(case, p, mats)
    clean = r27.read_clean(case, p)
    op = r27.operator(case, p, starts, st, draw, device)
    support = op.mask.cpu().numpy() & ~light_y(noisy)
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    tick = time.perf_counter()
    x1, sigma = stage1(y, op, support, dru)
    with torch.no_grad():
        sharp = torch.from_numpy(ref).permute(2, 0, 1).float().div(255).to(device)
        e = op.forward(sharp).clamp(0, 1) - clean.permute(2, 0, 1).to(device)
        e2 = box(e.square().mean(0).cpu().numpy().astype(np.float64))
        maps = inputs(y, x1, op, support, sigma)
    target = sigma**2 / (sigma**2 + e2)
    return {
        "case": case,
        "draw": draw,
        "clean": p == perturb.Perturbation(),
        "sigma": sigma,
        "inputs": maps.half(),
        "target": torch.from_numpy(target.astype(np.float32)).half(),
        "support": torch.from_numpy(support),
        "seconds": time.perf_counter() - tick,
    }


def guard(path):
    """Smoke and pilot outputs must never land in a gallery/rows location (auditor, P1)."""
    text = str(path)
    assert "s24-r20" not in text and "gallery" not in text and not text.endswith("rows.jsonl"), text
    return path


def deterministic():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def samples(args):
    guard(args.out)
    deterministic()
    device = torch.device(args.device)
    ids = p2_ids(args.split)[: args.frames]
    work = [(c, d) for c in ids for d in range(r27.DRAWS)]
    shards = [work[i : i + r27.SHARD] for i in range(0, len(work), r27.SHARD)]
    part, parts = map(int, args.part.split("/"))
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    args.out.mkdir(parents=True, exist_ok=True)
    for k in range(part, len(shards), parts):
        path = args.out / f"{args.split}_{k:03d}.pt"
        if valid(path):
            continue
        tick = time.perf_counter()
        rows = [
            make_sample(c, d, dru, starts, st, mats, device) for c, d in shards[k][: args.limit]
        ]
        write(rows, path)
        per = (time.perf_counter() - tick) / len(rows)
        print("SHARD", path.name, len(rows), f"{per:.1f}s/sample", flush=True)
    print("SAMPLES_DONE", flush=True)


class TrustNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = RefineHead(**ARCH)

    def forward(self, maps):
        return FLOOR_W + (1 - FLOOR_W) * torch.sigmoid(self.head.correction(maps) + BIAS)


def crops(rows, gen, device):
    maps, target, mask = [], [], []
    c = r27.CROP
    for i in torch.randint(len(rows), (r27.BATCH,), generator=gen).tolist():
        r = rows[i]
        a = int(torch.randint(r["inputs"].shape[1] - c + 1, (1,), generator=gen))
        b = int(torch.randint(r["inputs"].shape[2] - c + 1, (1,), generator=gen))
        maps.append(r["inputs"][:, a : a + c, b : b + c])
        target.append(r["target"][None, a : a + c, b : b + c])
        mask.append(r["support"][None, a : a + c, b : b + c])
    return (
        torch.stack(maps).float().to(device),
        torch.stack(target).float().to(device),
        torch.stack(mask).to(device),
    )


def masked_mse(w, target, mask):
    return ((w - target).square() * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def held_out(model, rows, device):
    loss, clean_low = [], []
    for r in rows:
        w = model(r["inputs"][None].float().to(device))[0]
        t, m = r["target"][None].float().to(device), r["support"][None].to(device)
        loss.append(float(masked_mse(w, t, m)))
        if r["clean"]:
            clean_low.append(float((w[m] < 0.5).float().mean()))
    return {
        "held_mse": float(np.mean(loss)) if loss else None,
        "clean_frac_w_lt_0.5": float(np.mean(clean_low)) if clean_low else None,
    }


def train(args):
    guard(args.out)
    device = torch.device(args.device)
    torch.manual_seed(0)
    rows, held = r27.load(args.data, "train"), r27.load(args.data, "held")
    model = TrustNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )
    gen = torch.Generator().manual_seed(0)
    losses, tick = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        maps, target, mask = crops(rows, gen, device)
        loss = masked_mse(model(maps), target, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == args.steps:
            log = {
                "step": step,
                "train_mse": float(np.mean(losses)),
                "s_per_step": (time.perf_counter() - tick) / step,
            } | held_out(model, held, device)
            print("LOG", json.dumps(log), flush=True)
            losses = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "arch": ARCH, "steps": args.steps}, args.out)
    print("TRAIN_DONE", flush=True)


_CACHE = {}


def weight(y, op, support, dru, ckpt=None):
    """§30 W for one restoration: pass 1 (one gB stage) → inputs → w (1 × H × W, in (0, 1])."""
    ckpt = ckpt or CKPT
    if ckpt not in _CACHE:
        net = TrustNet()
        net.load_state_dict(torch.load(ckpt, map_location="cpu")["state"])
        _CACHE[ckpt] = net.eval().to(y.device)
    x1, sigma = stage1(y, op, support, dru)
    with torch.no_grad():
        w = _CACHE[ckpt](inputs(y, x1, op, support, sigma)[None].to(y.device))[0]
    print("W30", json.dumps(engagement(w[0].cpu().numpy(), maps_proxy(y, op), support)), flush=True)
    return w


def maps_proxy(y, op):
    lum = y.mean(0).cpu().numpy().astype(np.float64)
    grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1)) / 8
    return box(psf_length(op.homographies.cpu().double(), lum.shape) * grad)


def engagement(w, proxy, support):
    """Fraction of support with w < 0.5: overall, in the strong-edge band (L·|∇y| top 10 %) and in
    the rest (auditor amendment 3)."""
    edge = proxy >= np.quantile(proxy[support], 0.9)
    low = w < 0.5

    def frac(m):
        return float(low[m].mean()) if m.any() else None

    return {
        "mean": float(w[support].mean()),
        "lt_0.5": frac(support),
        "lt_0.5_edges": frac(support & edge),
        "lt_0.5_rest": frac(support & ~edge),
    }


def target_report(args):
    """Amendment 1, before training: on clean samples, the fraction of support with w* < 0.5."""
    out = {}
    for split in ("train", "held"):
        rows = [r for r in r27.load(args.data, split) if r["clean"]]
        fr = [float((r["target"].float()[r["support"]] < 0.5).float().mean()) for r in rows]
        out[split] = {
            "n_clean": len(rows),
            "mean_frac_target_lt_0.5": float(np.mean(fr)) if fr else None,
            "max": float(np.max(fr)) if fr else None,
        }
    print("TARGET", json.dumps(out), flush=True)


def check0(args):
    """Amendment 2: step-0 W (w ≡ 1e-3 + (1 − 1e-3)·sigmoid(4) ≈ 0.982) vs gB on one S sample;
    pass if |Δ PSNR| ≤ 0.05 dB."""
    from gyrorestore.benchmark import gyroblur_metrics

    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    starts, st = stream(ROOT)
    case, p = r27.committed_ids("train")[0], perturb.Perturbation()
    noisy, ref = r27.observed(case, p, rsblur.matrices())
    op = r27.operator(case, p, starts, st, 0, device)
    support = op.mask.cpu().numpy() & ~light_y(noisy)
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    with torch.no_grad():
        w0 = TrustNet().to(device)(torch.zeros(1, 5, *SHAPE, device=device))[0]
    base, _ = dpir(y, op, support, dru, False)
    step0, _ = dpir(y, op, support, dru, False, data_weight=w0)
    d = gyroblur_metrics(step0.cpu(), ref)["psnr_db"] - gyroblur_metrics(base.cpu(), ref)["psnr_db"]
    print(
        "CHECK0",
        json.dumps({"case": case, "w0": float(w0.mean()), "delta_db": d, "pass": abs(d) <= 0.05}),
    )


def drunet_on(device):
    key = ("dru", str(device))
    if key not in _CACHE:
        _CACHE[key] = load_drunet(
            DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
        )
    return _CACHE[key]


def w1_terms(y, op):
    """Arm w1 (§30, 1 stage): restore_pnp kwargs for ONE weighted stage at the fitted σ*."""
    support = op.mask.cpu().numpy() & ~light_y(y.permute(1, 2, 0).cpu())
    w = weight(y, op, support, drunet_on(y.device))
    sigma = json.loads(SIGMA_STAR.read_text())["sigma_star_255"] / 255
    return {"data_weight": w, "stages": 1, "start_sigma": sigma}


def fit_sigma(args):
    """1-D σ* fit on the w1 pipeline itself (auditor): train ids [150:170], unused by the pilot,
    one draw each from the frozen ranges (≈ 20 % clean), W on. Objective: mean PSNR; any level
    within 0.05 dB of the best → the LARGER σ."""
    from gyrorestore.benchmark import gyroblur_metrics

    device = torch.device(args.device)
    dru = drunet_on(device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    global CKPT
    CKPT = args.ckpt
    ids = p2_ids("fit")
    assert not set(ids) & (set(p2_ids("train")) | set(p2_ids("held"))) and len(ids) == 20
    ids, grid = ids[: args.frames], args.grid or GRID  # smoke: fewer frames / levels
    out = guard(args.record)
    scores = {g: [] for g in grid}
    for case in ids:
        p = perturb.sample(random.Random(f"r30-fit-{case}"), SHAPE[1], SHAPE[0])
        noisy, ref = r27.observed(case, p, mats)
        op = r27.operator(case, p, starts, st, 0, device)
        support = op.mask.cpu().numpy() & ~light_y(noisy)
        y = noisy.permute(2, 0, 1).float().contiguous().to(device)
        w = weight(y, op, support, dru)
        for g in grid:
            x, _ = dpir(y, op, support, dru, False, data_weight=w, stages=1, start_sigma=g / 255)
            scores[g].append(gyroblur_metrics(x.cpu(), ref)["psnr_db"])
        row = {g: round(v[-1], 3) for g, v in scores.items()}
        print("FIT", case, p == perturb.Perturbation(), json.dumps(row), flush=True)
    means = {g: float(np.mean(v)) for g, v in scores.items()}
    top = max(means.values())
    best = max(g for g, m in means.items() if m >= top - 0.05)  # tie-break: larger σ
    record = {"sigma_star_255": best, "mean_psnr": means, "ids": "train[150:170]",
              "checkpoint": str(CKPT)}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("SIGMA_STAR", best, json.dumps(means), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("samples")
    s.add_argument("--split", choices=("train", "held"), required=True)
    s.add_argument("--frames", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--part", default="0/1")
    s.add_argument("--limit", type=int, default=r27.SHARD)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", type=Path, default=CKPT)
    t.add_argument("--log-every", type=int, default=200)
    r = sub.add_parser("target-report")
    r.add_argument("--data", type=Path, required=True)
    sub.add_parser("check0")
    f = sub.add_parser("fit-sigma")
    f.add_argument("--ckpt", type=Path, default=CKPT)
    f.add_argument("--frames", type=int, default=20)
    f.add_argument("--grid", type=int, nargs="*")
    f.add_argument("--record", type=Path, default=SIGMA_STAR)
    args = parser.parse_args()
    {
        "samples": samples,
        "train": train,
        "target-report": target_report,
        "check0": check0,
        "fit-sigma": fit_sigma,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
