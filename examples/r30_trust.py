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
    """Amendment 3 plumbing gate: data_weight ≡ 1 vs no weight, |Δ PSNR| ≤ 1e-3 dB at 8 and 1
    stages. The step-0 W (≡ 0.982, i.e. ρ × 1.018) Δ is reported, not gated."""
    from gyrorestore.benchmark import gyroblur_metrics

    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    starts, st = stream(ROOT)
    case, p = p2_ids("fit")[0], perturb.Perturbation()
    noisy, ref = r27.observed(case, p, rsblur.matrices())
    op = r27.operator(case, p, starts, st, 0, device)
    support = op.mask.cpu().numpy() & ~light_y(noisy)
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    with torch.no_grad():
        w0 = TrustNet().to(device)(torch.zeros(1, 5, *SHAPE, device=device))[0]
    out = {"case": case, "w0": float(w0.mean())}
    for stages in (8, 1):
        psnr = {}
        for name, w in (("none", None), ("one", torch.ones_like(w0)), ("step0", w0)):
            x, _ = dpir(y, op, support, dru, False, stages=stages, data_weight=w)
            psnr[name] = gyroblur_metrics(x.cpu(), ref)["psnr_db"]
        out[stages] = {"one_minus_none": psnr["one"] - psnr["none"],
                       "step0_minus_none": psnr["step0"] - psnr["none"]}  # fmt: skip
    out["pass"] = all(abs(out[k]["one_minus_none"]) <= 1e-3 for k in (8, 1))
    print("CHECK0", json.dumps(out), flush=True)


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


C_GRID = (0.25, 0.35, 0.5, 0.7, 0.85, 1.0)  # uniform-weight control (amendment 3, audit E1)
TOL, MAX_EXTEND = 0.05, 4


def select(means):
    """means {(σ255, c): mean PSNR} → (best, edges). Best: within TOL dB of the top → larger σ, then
    larger c. edges: the moves that the pre-registered edge rule asks for ("sigma_low",
    "sigma_high", "c_low"; c = 1.0 is the natural ceiling of w)."""
    top = max(means.values())
    best = max((k for k, m in means.items() if m >= top - TOL), key=lambda k: (k[0], k[1] or 0))
    sigmas = sorted({k[0] for k in means})
    cs = sorted({k[1] for k in means if k[1] is not None})
    edges = []
    if best[0] == sigmas[0]:
        edges.append("sigma_low")
    if best[0] == sigmas[-1]:
        edges.append("sigma_high")
    if cs and best[1] == cs[0] and cs[0] > 0.05:
        edges.append("c_low")
    return best, edges


def extend(sigmas, cs, edges):
    """Edge rule: extend σ by the grid's end ratio; c by ×0.7 (floor 0.05)."""
    sigmas, cs = list(sigmas), list(cs)
    if "sigma_low" in edges:
        sigmas.insert(0, round(sigmas[0] ** 2 / sigmas[1], 2))
    if "sigma_high" in edges:
        sigmas.append(round(sigmas[-1] ** 2 / sigmas[-2], 2))
    if "c_low" in edges:
        cs.insert(0, max(round(cs[0] * 0.7, 4), 0.05))
    return sigmas, cs


def fit(args):
    """Fit on the 20 P2 "fit" frames (one draw each, frozen ranges, ≈ 20 % clean), 1 stage.
    arm w1: σ* with the trained W. arm uniform: w ≡ c, joint c × σ* (amendment 3, audit E1/E2).
    Objective mean PSNR; select() tie-break; edge rule up to MAX_EXTEND times per fit."""
    from gyrorestore.benchmark import gyroblur_metrics

    device = torch.device(args.device)
    dru = drunet_on(device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    global CKPT
    CKPT = args.ckpt
    ids = p2_ids("fit")
    assert not set(ids) & (set(p2_ids("train")) | set(p2_ids("held"))) and len(ids) == 20
    ids = ids[: args.frames]  # smoke: fewer frames
    out = guard(args.record)
    frames = []
    for case in ids:
        p = perturb.sample(random.Random(f"r30-fit-{case}"), SHAPE[1], SHAPE[0])
        noisy, ref = r27.observed(case, p, mats)
        op = r27.operator(case, p, starts, st, 0, device)
        support = op.mask.cpu().numpy() & ~light_y(noisy)
        y = noisy.permute(2, 0, 1).float().contiguous().to(device)
        w = weight(y, op, support, dru) if args.arm == "w1" else torch.ones_like(y[:1])
        frames.append((case, y, op, support, ref, w))
    sigmas = list(args.grid or GRID)
    cs = list(C_GRID) if args.arm == "uniform" else [None]
    scores = {}
    for _ in range(MAX_EXTEND + 1):
        for s in sigmas:
            for c in cs:
                if (s, c) in scores:
                    continue
                scores[s, c] = []
                for _case, y, op, support, ref, w in frames:
                    wc = w if c is None else w * c
                    x, _ = dpir(
                        y, op, support, dru, False, data_weight=wc, stages=1, start_sigma=s / 255
                    )
                    scores[s, c].append(gyroblur_metrics(x.cpu(), ref)["psnr_db"])
                print("FIT", args.arm, s, c, round(float(np.mean(scores[s, c])), 3), flush=True)
        means = {k: float(np.mean(v)) for k, v in scores.items()}
        best, edges = select(means)
        if not edges:
            break
        sigmas, cs = extend(sigmas, cs, edges)
    record = {"arm": args.arm, "sigma_star_255": best[0], "c": best[1], "edges_unresolved": edges,
              "table": [{"sigma255": k[0], "c": k[1], "mean_psnr": m} for k, m in sorted(
                  means.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0))],
              "ids": "p2 fit", "ids_sha": P2_SHA,
              "checkpoint": str(CKPT) if args.arm == "w1" else None}  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(
        "FIT_DONE",
        json.dumps({k: record[k] for k in ("arm", "sigma_star_255", "c", "edges_unresolved")}),
        flush=True,
    )


ORACLE_REFS = {"selected": (25, 0.35), "sigma_only": (15, 1.0)}  # §30 pre-registered references


def oracle_case(case, regime, starts, st, mats, device):
    """(noisy, ref, op, support). "r27": one perturbed draw (seed "r30-fit-{case}"); "fair": the
    S50 evaluation path (gamma_wrap.run_s: u018_pilot.dev_case + the GyroDeblurNet-fair field)."""
    if regime == "fair":
        from gamma_wrap import MotionBlur, converted, fair_field, u018_pilot, window

        noisy, ref, _, _, _ = u018_pilot.dev_case(ROOT, case, starts, st, mats)
        h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE)
    else:
        p = perturb.sample(random.Random(f"r30-fit-{case}"), SHAPE[1], SHAPE[0])
        noisy, ref = r27.observed(case, p, mats)
        op = r27.operator(case, p, starts, st, 0, device)
    noisy = torch.as_tensor(noisy)
    return noisy, ref, op, op.mask.cpu().numpy() & ~light_y(noisy)


def describe(noisy, op, support):
    """Descriptive predictors (auditor, §30): median PSF length over the support, blind σ."""
    length = psf_length(op.homographies.cpu().double(), support.shape)
    sigma = max(blind_sigma(noisy.numpy(), support), FLOOR)
    return {"psf_len": float(np.median(length[support])), "blind_sigma": float(sigma)}


def oracle_desc(args):
    """Descriptors only (no restoration, CPU), for rows written before `describe` existed."""
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    out = guard(args.out)
    for case in p2_ids("held")[: args.frames]:
        noisy, _, op, support = oracle_case(case, args.regime, starts, st, mats, "cpu")
        with out.open("a") as f:
            f.write(json.dumps({"case": case} | describe(noisy, op, support)) + "\n")


def oracle(args):
    """§30 per-frame oracle ceiling (pre-registered a4d1619): P2 held[:N], one perturbed draw each
    (seed "r30-fit-{case}"), uniform weight c × σ full grid, 1 stage. Resumable jsonl, one row per
    frame: {"case", "psnr": {"σ_c": dB}}."""
    from gyrorestore.benchmark import gyroblur_metrics

    device = torch.device(args.device)
    dru = drunet_on(device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    out = guard(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["case"] for x in out.read_text().splitlines()} if out.exists() else set()
    for case in p2_ids("held")[: args.frames]:
        if case in done:
            continue
        noisy, ref, op, support = oracle_case(case, args.regime, starts, st, mats, device)
        y = noisy.permute(2, 0, 1).float().contiguous().to(device)
        psnr = {}
        for s in GRID:
            for c in C_GRID:
                w = torch.full_like(y[:1], c)
                x, _ = dpir(
                    y, op, support, dru, False, data_weight=w, stages=1, start_sigma=s / 255
                )
                psnr[f"{s}_{c}"] = gyroblur_metrics(x.cpu(), ref)["psnr_db"]
            print("ORACLE_SIGMA", case, s, flush=True)  # liveness for the stall watcher
        with out.open("a") as f:
            f.write(json.dumps({"case": case, "psnr": psnr} | describe(noisy, op, support)) + "\n")
        print("ORACLE", case, f"{max(psnr.values()):.3f}", flush=True)


def oracle_stats(rows, resamples=1000):
    """Gap = per-frame best cell − the reference cell; decision (a4d1619): mean ≥ 0.5 dB AND
    frame-bootstrap CI low > 0.3 dB, for BOTH references → step 2 is worth building."""
    rng = np.random.default_rng(np.frombuffer(b"s30-orac", np.uint64))
    out = {}
    for name, (s, c) in ORACLE_REFS.items():
        gap = np.array([max(r["psnr"].values()) - r["psnr"][f"{s}_{c}"] for r in rows])
        boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(resamples)]
        lo = float(np.quantile(boot, 0.025))
        out[name] = {"mean": float(gap.mean()), "median": float(np.median(gap)),
                     "p90": float(np.quantile(gap, 0.9)), "ci95_low": lo,
                     "pass": bool(gap.mean() >= 0.5 and lo > 0.3)}  # fmt: skip
    out["n_frames"] = len(rows)
    out["step2_worth_building"] = all(out[k]["pass"] for k in ORACLE_REFS)
    return out


def oracle_report(args):
    from scipy.stats import spearmanr

    rows = [json.loads(x) for x in args.rows.read_text().splitlines()]
    print("ORACLE_STATS", json.dumps(oracle_stats(rows)), flush=True)
    if args.desc:
        extra = {r["case"]: r for r in map(json.loads, args.desc.read_text().splitlines())}
        rows = [extra[r["case"]] | r for r in rows]
    if all("psf_len" in r for r in rows):  # descriptive only (auditor): best σ vs predictors
        best = [int(max(r["psnr"], key=r["psnr"].get).split("_")[0]) for r in rows]
        keys = ("psf_len", "blind_sigma")
        rho = {k: float(spearmanr(best, [r[k] for r in rows])[0]) for k in keys}
        print("ORACLE_SPEARMAN", json.dumps(rho), flush=True)


def auc(pos, neg):
    """P(score_pos > score_neg) + ½ P(=), by ranks (Mann–Whitney)."""
    from scipy.stats import rankdata

    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


PIXELS_PER_ROW = (
    5000  # ponytail: seeded edge-band subsample per held sample keeps the bootstrap fast
)


@torch.no_grad()
def pilot_stats(rows, w_maps, const):
    """Pilot gates C1, C2a, C2b (019 §30, audited) from held rows and their predicted w (H × W)."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    mse, mse_c, low, low_c, per_frame, edge_px = [], [], [], [], {}, []
    edge_frac, rest_frac = [], []
    for r, w in zip(rows, w_maps, strict=True):
        t, m = r["target"].float().numpy(), r["support"].numpy().astype(bool)
        proxy = r["inputs"][1].float().numpy()
        mse.append(((w - t) ** 2)[m].mean())
        mse_c.append(((const - t) ** 2)[m].mean())
        sub = m & (t < 0.9)
        if sub.any():
            low.append(((w - t) ** 2)[sub].mean())
            low_c.append(((const - t) ** 2)[sub].mean())
        per_frame.setdefault(r["case"], []).append(
            (float((1 - w)[m].mean()), float((1 - t)[m].mean()))
        )
        edge = m & (proxy >= np.quantile(proxy[m], 0.9))
        edge_frac.append((w[edge] < 0.5).mean())
        rest_frac.append((w[m & ~edge] < 0.5).mean())
        idx = np.flatnonzero(edge)
        idx = rng.choice(idx, min(PIXELS_PER_ROW, len(idx)), replace=False)
        edge_px.append((r["case"], t.ravel()[idx] < 0.5, 1 - w.ravel()[idx], proxy.ravel()[idx]))

    def aucs(sel):
        lab = np.concatenate([e[1] for e in sel])
        s_w, s_p = np.concatenate([e[2] for e in sel]), np.concatenate([e[3] for e in sel])
        return auc(s_w[lab], s_w[~lab]), auc(s_p[lab], s_p[~lab])

    a_w, a_p = aucs(edge_px)
    cases = sorted(per_frame)
    boot = []
    brng = np.random.default_rng(np.frombuffer(b"s30-c2a\0", np.uint64))
    for _ in range(1000):
        pick = brng.choice(cases, len(cases))
        d = aucs([e for c in pick for e in edge_px if e[0] == c])
        boot.append(d[0] - d[1])
    frame_means = np.array([np.mean(v, 0) for v in per_frame.values()])
    rho = float(spearmanr(frame_means[:, 0], frame_means[:, 1]).statistic)
    c1 = float(np.mean(mse)) < 0.8 * float(np.mean(mse_c))
    lo = float(np.quantile(boot, 0.025))
    c2a = a_w >= 0.70 and a_w - a_p >= 0.05 and lo > 0
    return {
        "C1": {"mse": float(np.mean(mse)), "const_mse": float(np.mean(mse_c)), "const": const,
               "mse_wstar_lt_0.9": float(np.mean(low)) if low else None,
               "const_mse_wstar_lt_0.9": float(np.mean(low_c)) if low_c else None, "pass": c1},
        "C2a": {"auc_w": a_w, "auc_proxy": a_p, "diff_ci95_low": lo, "pass": bool(c2a)},
        "C2b": {"spearman": rho, "n_frames": len(cases), "pass": rho >= 0.5},
        "reported_edge_vs_rest": {"edge": float(np.mean(edge_frac)),
                                  "rest": float(np.mean(rest_frac))},
    }  # fmt: skip


def pilot_eval(args):
    device = torch.device(args.device)
    net = TrustNet()
    net.load_state_dict(torch.load(args.ckpt, map_location="cpu")["state"])
    net = net.eval().to(device)
    train_rows = r27.load(args.data, "train")
    num = sum(float(r["target"].float()[r["support"]].sum()) for r in train_rows)
    den = sum(int(r["support"].sum()) for r in train_rows)
    held = r27.load(args.data, "held")
    del train_rows
    with torch.no_grad():
        w_maps = [net(r["inputs"][None].float().to(device))[0, 0].cpu().numpy() for r in held]
    stats = pilot_stats(held, w_maps, num / den)
    print("PILOT", json.dumps(stats), flush=True)
    out = guard(args.record)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1) + "\n")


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
    f = sub.add_parser("fit")
    f.add_argument("--arm", choices=("w1", "uniform"), required=True)
    f.add_argument("--ckpt", type=Path, default=CKPT)
    f.add_argument("--frames", type=int, default=20)
    f.add_argument("--grid", type=int, nargs="*")
    f.add_argument("--record", type=Path, default=SIGMA_STAR)
    o = sub.add_parser("oracle")
    o.add_argument("--frames", type=int, required=True)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--regime", choices=("r27", "fair"), default="r27")
    d = sub.add_parser("oracle-desc")
    d.add_argument("--frames", type=int, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--regime", choices=("r27", "fair"), default="r27")
    q = sub.add_parser("oracle-report")
    q.add_argument("--rows", type=Path, required=True)
    q.add_argument("--desc", type=Path)
    e = sub.add_parser("pilot-eval")
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--ckpt", type=Path, default=CKPT)
    e.add_argument("--record", type=Path, default=Path("reports/s30/pilot_gates.json"))
    args = parser.parse_args()
    {
        "samples": samples,
        "train": train,
        "target-report": target_report,
        "check0": check0,
        "fit": fit,
        "pilot-eval": pilot_eval,
        "oracle": oracle,
        "oracle-report": oracle_report,
        "oracle-desc": oracle_desc,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
