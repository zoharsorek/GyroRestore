#!/usr/bin/env python3
"""019 §27 S-trained artefact refiner (amendment 26a9b60, auditor-approved with notes).

samples  gB DPIR outputs on S train frames under a perturbed H_used (gyrorestore.perturb ranges);
         y stays S's own noisy observation. Order of operations (auditor):
           1. world: a moving object (if drawn) goes on S's clean avg_blur, BEFORE rsblur's noise;
           2. rates: read at t + t_d from the gyro stream, + bias, + GDN white noise, ÷ OIS gain;
           3. the S-fair field from those rates (supplement noise + centre shift), then "unshift";
           4. residual pivot/focal error: H' = A H A⁻¹, A = K' K⁻¹, applied AFTER unshift.
         A clean draw reproduces the S-fair path exactly. Each record stores RefineHead.features
         (fp16, raw x̂ and y), the sharp frame and the draw. Shards of SHARD samples, written via
         .tmp + rename + sha256 sidecar (head_cache); a valid shard is skipped on resume.
--base e1 (019 §27/§30 adapter plan, b40acbc / 15f8105): the 1-step early stop (1 stage,
         σ 49/255, weight 1) is the base for BOTH arms. A record keeps, full frame: s1 (the stage-1
         CG solve, the denoiser's input), z1 (the 1-step output), r1 = Hᵀ(H s1 − y), y (fp16),
         light_y, the valid mask, sharp, σ_u (gamma_denoise's scalar σ for s1) and the base PSNR.
         Arms (identical optimiser, schedule, batch, crops, seeds):
           refiner  RefineHead(ARCH, 11 ch) on [s1^γ, z1^γ, r1, light_y, valid]; out = z1 + f.
           adapter  AdaptedDRUNet on s1 at σ_u, cond [r1, light_y]; out replaces z1.
         --base gB8 is the approved 8-stage path below, unchanged.
train    RefineHead(width 16, encoder (1, 1, 2)); x̂ and y channels enter as clamp(t, 0, 1)^(1/2.2).
         L1 on 256² crops against sharp/255, in the space S PSNR is computed in (the restored image
         as it is clipped and quantised by gyroblur_metrics; no display gamma). AdamW lr 5e-4,
         wd 1e-4, cosine to 0, batch 16, seed 0; the LAST checkpoint ships. Every 200 steps: mean
         train loss and full-frame held-out PSNR (clean / perturbed), monitoring only.

    python examples/r27_refiner.py samples --split train|held --frames N --out DIR [--part i/n]
        [--base e1|gB8]
    python examples/r27_refiner.py train --data DIR --steps 2000 --out DIR [--base e1|gB8]
        [--arm refiner|adapter]
    python examples/r27_refiner.py gate --data DIR --ckpt DIR/last.pt --record F.json  # §27 no-harm
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
from head_cache import valid, write  # noqa: E402
from s26_ids import excluded  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream  # noqa: E402
from s_solver_check import DRUNET, ROOT  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.benchmark import K, gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import (  # noqa: E402
    COLOR_CHECKPOINT_SHA256,
    GAMMA,
    GAMMA_EPS,
    GAMMA_SIGMA_CAP,
    load_drunet,
)
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.refine import RefineHead  # noqa: E402

IDS, IDS_SHA = (
    Path("reports/s26/train_ids.json"),
    "f91c5003f3c2df0c004688aed302d4050e15c469ac3bd17e08fb8e02ab09240e",
)
DRAWS, SHARD, CROP, BATCH, LOG_EVERY = 2, 10, 256, 16, 200
ARCH = {"width": 16, "encoder": (1, 1, 2), "decoder": (1, 1, 1), "middle": 2, "channels": 23}
# channels: x_8, y, Hᵀr_8, r_8, valid, sat spread (RefineHead.features) + x_1, Hᵀr_1, r_1
FEATURES = RefineHead(**ARCH)  # only its parameter-free `features` is used here
E1 = {"stages": 1, "start_sigma": 49 / 255}  # §29 1-step early stop (r_t1.s2_terms "e1")
ARCH1 = ARCH | {"channels": 11}  # e1 refiner: s1^γ, z1^γ (3 + 3), r1 (3), light_y, valid
RANK = 7  # e1 adapter; stem 96 = gyrorestore.adapter default (auditor (b), 573,462 vs 571,571)


def committed_ids(split):
    record = json.loads(IDS.read_text())
    blob = json.dumps({"train": record["train"], "held_out": record["held_out"]}, sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == IDS_SHA, "train_ids.json changed"
    ids = record["train" if split == "train" else "held_out"]
    for name, banned in excluded().items():
        assert not set(ids) & banned, name
    return ids


def shifted_rates(st, s, t_d):
    """The 11 window timestamps and the gyro rates read t_d seconds later (linear interpolation)."""
    t_ns, rates = st[0][s : s + 11], st[1][s : s + 11]
    if t_d == 0:
        return t_ns, rates
    lo, hi = max(s - 20, 0), min(s + 31, len(st[0]))
    at = t_ns + round(t_d * 1e9)
    return t_ns, np.stack([np.interp(at, st[0][lo:hi], st[1][lo:hi, a]) for a in range(3)], 1)


def model_rates(rates, p, case, draw):
    """Bias + GDN white noise (seeded per draw), then the §31 alignment error R(dr) (camera-frame
    rates, left-multiplied as exposure_homographies' nuisance[4:7]), then ÷ OIS gain (y fixed:
    world gain → model). dr = 0 skips the rotation (bit-exact pre-§31 path)."""
    rates = rates + np.asarray(p.bias)
    if p.white:
        rng = np.random.default_rng(10 * case + draw)
        w = float(p.white)  # 1.0 for a frozen-range draw (exact), k for perturb.scale(p, k)
        rates = (
            rates
            + np.asarray(perturb.WHITE_MEAN) * w
            + rng.standard_normal(rates.shape) * np.asarray(perturb.WHITE_STD) * w
        )
    if any(p.dr):
        rates = rates @ Rotation.from_rotvec(p.dr).as_matrix().T
    return rates / p.ois


def pivot_focal(h, p):
    """Residual intrinsics error after unshift: H' = A H A⁻¹ with A = K' K⁻¹."""
    k = torch.tensor(K, dtype=h.dtype)
    k2 = k.clone()
    k2[:2, :2] *= p.focal
    k2[0, 2] += p.pivot[0]
    k2[1, 2] += p.pivot[1]
    a = k2 @ torch.linalg.inv(k)
    return a @ h @ torch.linalg.inv(a)


def world(clean, sat, p, case, mats):
    """S's noisy observation (dev_case's rsblur seeds); a drawn object moves in the CLEAN blur, so
    rsblur's noise is added after it and the object region keeps the surrounding noise level."""
    if p.obj:
        clean = perturb.add_object(clean.permute(2, 0, 1), p).permute(1, 2, 0).contiguous()
    return rsblur.synthesize(clean, sat, rsblur.sample(np.random.default_rng(case)), mats,
                             torch.Generator().manual_seed(case))  # fmt: skip


def read_clean(case, p):
    """S's noise-free averaged-frame blur, with the drawn object moved (§30's target world)."""
    from PIL import Image

    image = Image.open(ROOT / f"train/avg_blur/{case:06d}.png").convert("RGB")
    clean = torch.from_numpy(np.array(image, np.float32) / 255)
    if p.obj:
        clean = perturb.add_object(clean.permute(2, 0, 1), p).permute(1, 2, 0).contiguous()
    return clean


def observed(case, p, mats):
    from PIL import Image

    def read(d):
        image = Image.open(ROOT / f"train/{d}/{case:06d}.png").convert("RGB")
        return torch.from_numpy(np.array(image, np.float32) / 255)

    ref = np.array(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"))
    return world(read("avg_blur"), read("sat_mask"), p, case, mats), ref


def operator_v1(case, p, starts, st, draw, device):
    """Operator v1 (pre-timing-fix): the decoded CMF field (`hprime.knots_cmf`'s rule). Kept as the
    parity reference; `operator` is the fixed one."""
    s = starts[case - 1]
    t_ns, rates = shifted_rates(st, s, p.t_d)
    h, w = converted(fair_field(case, t_ns, model_rates(rates, p, case, draw))[0], "unshift")
    if p != perturb.Perturbation():
        h = pivot_focal(h, p)
    return MotionBlur(h.float().to(device), w.float().to(device), SHAPE)


def operator(case, p, starts, st, draw, device):
    """The full-frame H for perturbation p: hprime.poses (S's R1 render rule, 019 §32 timing fix) at
    v1's pose count (the decoded CMF field's 2 px count; density unchanged, auditor)."""
    from gyrorestore import hprime
    from gyrorestore.motion_field import decode

    t_ns, rates = shifted_rates(st, starts[case - 1], p.t_d)
    count = decode(fair_field(case, t_ns, model_rates(rates, p, case, draw))[0]).pose_count(2.0)
    h, w = hprime.poses(hprime.geometry(case, draw, p, (0, 0), count, starts, st, K))
    return MotionBlur(h.float().to(device), w.float().to(device), SHAPE)


def dpir_with_stage1(y, op, support, dru):
    """gB DPIR (gamma_wrap.dpir, unchanged) plus the stage-1 denoised iterate x_1."""
    seen = []
    original = gamma_wrap.gamma_denoise

    def recording(model, z, s, **kw):
        out = original(model, z, s, **kw)
        seen.append(out) if not seen else None
        return out

    gamma_wrap.gamma_denoise = recording
    try:
        x, info = gamma_wrap.dpir(y, op, support, dru, False)
    finally:
        gamma_wrap.gamma_denoise = original
    return x, info, seen[0]


def make_sample(case, draw, dru, starts, st, mats, device):
    p = perturb.sample(random.Random(f"r27-{case}-{draw}"), SHAPE[1], SHAPE[0])
    noisy, ref = observed(case, p, mats)
    op = operator(case, p, starts, st, draw, device)
    support = op.mask.cpu().numpy() & ~light_y(noisy)
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    x, info, x1 = dpir_with_stage1(y, op, support, dru)
    valid_t = torch.from_numpy(support).to(device)
    with torch.no_grad():
        late = FEATURES.features(x, y, op, valid_t)
        early = FEATURES.features(x1, y, op, valid_t)
        feats = torch.cat([late, early[:3], early[6:12]])  # + x_1, Hᵀr_1, r_1 (§28, auditor)
    return {
        "case": case,
        "draw": draw,
        "clean": p == perturb.Perturbation(),
        "perturbation": asdict(p),
        "features": feats.half().cpu(),
        "sharp": torch.from_numpy(ref),
        "gB_psnr": gyroblur_metrics(x.cpu(), ref)["psnr_db"],
        "seconds": info["seconds"],
    }


def scalar_sigma_u(z, sigma):
    """gamma_denoise's σ_u for sigma_map=False (drunet.py, line for line): one scalar per frame."""
    jac = sigma / GAMMA * z.clamp(min=GAMMA_EPS).mean(0, keepdim=True) ** (1 / GAMMA - 1)
    return float(jac.clamp(max=GAMMA_SIGMA_CAP).mean())


def e1_solve(y, op, support, dru, start=49, c=1.0):
    """The 1-step early stop (gamma_wrap.dpir, E1) plus s1, the CG solve hooked at gamma_denoise's
    input, and the σ it was denoised at: (z1, info, s1, sigma). §31: `start` (×1/255) and the
    uniform data weight `c` give the 1-stage pipeline at another (σ, c) (defaults: E1 exactly)."""
    seen, original = [], gamma_wrap.gamma_denoise

    def recording(model, z, s, **kw):
        seen.append((z.clone(), s))
        return original(model, z, s, **kw)

    gamma_wrap.gamma_denoise = recording
    try:
        pnp = dict(E1) if (start, c) == (49, 1.0) else {"stages": 1, "start_sigma": start / 255}
        if c != 1.0:
            pnp["data_weight"] = torch.full_like(y[:1], float(c))
        z1, info = gamma_wrap.dpir(y, op, support, dru, False, **pnp)
    finally:
        gamma_wrap.gamma_denoise = original
    ((s1, sigma),) = seen
    return z1, info, s1, sigma


def make_sample_e1(case, draw, dru, starts, st, mats, device):
    """1-step record: the same draw as make_sample; s1 hooked at gamma_denoise's input."""
    p = perturb.sample(random.Random(f"r27-{case}-{draw}"), SHAPE[1], SHAPE[0])
    noisy, ref = observed(case, p, mats)
    op = operator(case, p, starts, st, draw, device)
    light = light_y(noisy)
    support = op.mask.cpu().numpy() & ~light
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    z1, info, s1, sigma = e1_solve(y, op, support, dru)
    with torch.no_grad():
        r1 = op.adjoint(op.forward(s1) - y)
    return {
        "case": case,
        "draw": draw,
        "clean": p == perturb.Perturbation(),
        "perturbation": asdict(p),
        "s1": s1.half().cpu(),
        "z1": z1.half().cpu(),
        "r1": r1.half().cpu(),
        "y": y.half().cpu(),
        "light": torch.from_numpy(light),
        "valid": op.mask.cpu(),
        "sigma_u": scalar_sigma_u(s1, sigma),
        "sharp": torch.from_numpy(ref),
        "base_psnr": gyroblur_metrics(z1.cpu(), ref)["psnr_db"],
        "seconds": info["seconds"],
    }


def samples(args):
    device = torch.device(args.device)
    ids = committed_ids(args.split)[: args.frames]
    work = [(c, d) for c in ids for d in range(DRAWS)]
    shards = [work[i : i + SHARD] for i in range(0, len(work), SHARD)]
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
            (make_sample_e1 if args.base == "e1" else make_sample)(
                c, d, dru, starts, st, mats, device
            )
            for c, d in shards[k][: args.limit]
        ]
        write(rows, path)
        print(
            "SHARD",
            path.name,
            len(rows),
            f"{(time.perf_counter() - tick) / len(rows):.1f}s/sample",
            flush=True,
        )
    print("SAMPLES_DONE", flush=True)


class Model(torch.nn.Module):
    """RefineHead on stored features; x̂ and y enter in display gamma, the correction adds to x̂."""

    def __init__(self):
        super().__init__()
        self.head = RefineHead(**ARCH)

    def forward(self, feats):
        x = feats[:, :3]

        def shown(t):
            return t.clamp(0, 1) ** (1 / 2.2)

        parts = [shown(feats[:, :6]), feats[:, 6:14], shown(feats[:, 14:17]), feats[:, 17:]]
        return x + self.head.correction(torch.cat(parts, 1))


def shown(t):
    return t.clamp(0, 1) ** (1 / 2.2)


def denoise_e1(model, s1, sigma_u, cond=None):
    """gamma_denoise(sigma_map=False) on N×3×H×W with a GIVEN scalar σ_u per image (the full
    frame's, so a crop sees the frame's σ); `cond` goes to the adapter. Ops as gamma_denoise."""
    height, width = s1.shape[-2:]
    pad = (0, -width % 8, 0, -height % 8)
    u = F.pad(s1.clamp(min=GAMMA_EPS) ** (1 / GAMMA), pad, mode="replicate")
    s = torch.as_tensor(sigma_u, dtype=u.dtype, device=u.device).reshape(-1, 1, 1, 1)
    inputs = torch.cat((u, s.expand(len(u), 1, *u.shape[-2:])), dim=1)
    out = model(inputs) if cond is None else model(inputs, F.pad(cond, pad, mode="replicate"))
    return out[:, :, :height, :width].clamp(min=0) ** GAMMA


class Refiner1(torch.nn.Module):
    """e1 refiner: RefineHead(ARCH1) on [s1^γ, z1^γ, r1, light_y, valid]; correction adds to z1."""

    def __init__(self):
        super().__init__()
        self.head = RefineHead(**ARCH1)

    def forward(self, b):
        parts = [shown(b["s1"]), shown(b["z1"]), b["r1"], b["light"], b["valid"]]
        return b["z1"] + self.head.correction(torch.cat(parts, 1))


class Adapter1(torch.nn.Module):
    """e1 adapter: AdaptedDRUNet (frozen DRUNet) on s1 at the frame's σ_u, cond [r1, light_y]."""

    def __init__(self, dru):
        super().__init__()
        from gyrorestore.adapter import AdaptedDRUNet

        self.net = AdaptedDRUNet(dru, rank=RANK)

    def forward(self, b):
        return denoise_e1(self.net, b["s1"], b["sigma_u"], torch.cat([b["r1"], b["light"]], 1))


def overfit_gap(steps, train, held, total):
    """Auditor D: held loss at its minimum before 50% of steps AND train loss falling ≥ 20%
    after that point."""
    i = int(np.argmin(held))
    return bool(steps[i] < 0.5 * total and train[-1] <= 0.8 * train[i])


def batch_e1(rows, idx, window, device):
    """Rows (or crops) → the float batch both e1 arms take; window (r, c, size), size 0 = full."""
    keys = ("s1", "z1", "r1", "light", "valid")
    out = {k: [] for k in (*keys, "sharp")}
    for i, (r, c, n) in zip(idx, window, strict=True):
        cut = (slice(None), slice(r, r + n), slice(c, c + n)) if n else (slice(None),) * 3
        for k in keys:
            t = rows[i][k] if rows[i][k].dim() == 3 else rows[i][k][None]
            out[k].append(t[cut].float())
        out["sharp"].append(rows[i]["sharp"].permute(2, 0, 1)[cut].float() / 255)
    b = {k: torch.stack(v).to(device) for k, v in out.items()}
    b["sigma_u"] = torch.tensor([rows[i]["sigma_u"] for i in idx], device=device)
    return b


def crops_e1(rows, gen, device):
    """The same draw order as `crops`: index, then row, then column, per sample."""
    idx, window = [], []
    for i in torch.randint(len(rows), (BATCH,), generator=gen).tolist():
        h, w = rows[i]["s1"].shape[1:]
        r = int(torch.randint(h - CROP + 1, (1,), generator=gen))
        c = int(torch.randint(w - CROP + 1, (1,), generator=gen))
        idx.append(i)
        window.append((r, c, CROP))
    return batch_e1(rows, idx, window, device)


@torch.no_grad()
def held_e1(model, rows, device):
    out = {k: [] for k in ("clean", "perturbed", "delta_clean", "delta_perturbed", "l1")}
    for i, r in enumerate(rows):
        b = batch_e1(rows, [i], [(0, 0, 0)], device)
        pred = model(b)
        ref = r["sharp"].numpy()
        refined = gyroblur_metrics(pred[0].cpu(), ref)["psnr_db"]
        kind = "clean" if r["clean"] else "perturbed"
        out[kind].append(refined)
        out[f"delta_{kind}"].append(refined - r["base_psnr"])
        out["l1"].append(float(F.l1_loss(pred, b["sharp"])))
    return {k: float(np.mean(v)) if v else None for k, v in out.items()}


def sync(device):
    torch.cuda.synchronize() if device.type == "cuda" else None


def train_e1(args):
    device = torch.device(args.device)
    torch.manual_seed(0)
    rows, held = load(args.data, "train"), load(args.data, "held")
    if args.arm == "adapter":
        dru = load_drunet(
            DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
        )
        model = Adapter1(dru).to(device)
    else:
        model = Refiner1().to(device)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    print("PARAMS", args.arm, sum(p.numel() for p in trainable.values()), flush=True)
    if args.arm == "adapter":
        from gyrorestore.adapter import param_report

        print("PARAMS_BY_MODULE", json.dumps(param_report(model.net)), flush=True)
    opt = torch.optim.AdamW(trainable.values(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )
    gen = torch.Generator().manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    losses, tick, curve = [], time.perf_counter(), []
    for step in range(1, args.steps + 1):
        b = crops_e1(rows, gen, device)
        loss = F.l1_loss(model(b), b["sharp"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % args.log_every == 0 or step == args.steps:
            sync(device)
            log = {"step": step, "train_l1": float(np.mean(losses)),
                   "s_per_step": (time.perf_counter() - tick) / step}  # fmt: skip
            if held:
                log |= {f"held_{k}": v for k, v in held_e1(model, held, device).items()}
                curve.append((step, log["train_l1"], log["held_l1"]))
            print("LOG", json.dumps(log), flush=True)
            losses = []
    if held:
        steps, tr, hl = zip(*curve, strict=True)
        print("OVERFIT_GAP", str(overfit_gap(steps, tr, hl, args.steps)).lower(), flush=True)
        b = batch_e1(held, [0], [(0, 0, 0)], device)
        with torch.no_grad():
            model(b)
            sync(device)
            tick = time.perf_counter()
            model(b)
            sync(device)
        print("INFER_MS", args.arm, f"{(time.perf_counter() - tick) * 1e3:.1f}", flush=True)
    state = {n: t for n, t in model.state_dict().items() if n in trainable}
    arch = ARCH1 if args.arm == "refiner" else {"rank": RANK}
    record = {"state": state, "arm": args.arm, "arch": arch, "steps": args.steps}
    torch.save(record, args.out / "last.pt")
    print("TRAIN_DONE", flush=True)


CLEAN_NO_HARM_DB = -0.1  # §27 gate (537b8b3): clean held-out no-harm, CI low > −0.1 dB


def gate(args):
    """§27 refiner gate, per arm (537b8b3): on the held samples (e1 or §31 chain base), Δ = refined
    − base PSNR; clean draws: paired case bootstrap, pass iff CI low > CLEAN_NO_HARM_DB; perturbed
    draws descriptive. S50 / V1 9–20 no-harm and the R20 gallery run in s31_eval (full vs base)."""
    from s30_predictor import bootstrap

    device = torch.device(args.device)
    record = torch.load(args.ckpt, weights_only=False)
    assert record["arm"] == "refiner", record["arm"]  # the adapter arm is deferred (§31)
    model = Refiner1().to(device)
    model.load_state_dict(record["state"])
    model.eval()
    held = load(args.data, "held")
    delta = {True: [], False: []}
    cases = {True: [], False: []}
    with torch.no_grad():
        for i, r in enumerate(held):
            pred = model(batch_e1(held, [i], [(0, 0, 0)], device))
            refined = gyroblur_metrics(pred[0].cpu(), r["sharp"].numpy())["psnr_db"]
            delta[r["clean"]].append(refined - r["base_psnr"])
            cases[r["clean"]].append(r["case"])
    rec = {"n": len(held), "steps": record["steps"]}
    for kind, clean in (("clean", True), ("perturbed", False)):
        rec[kind] = bootstrap(delta[clean], cases[clean]) if delta[clean] else None
    rec["clean_no_harm_pass"] = rec["clean"] is not None and (
        rec["clean"]["ci95"][0] > CLEAN_NO_HARM_DB
    )
    print("GATE_REFINER", json.dumps(rec), flush=True)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def load(folder, split):
    rows = []
    for path in sorted(Path(folder).glob(f"{split}_*.pt")):
        assert valid(path), path
        rows += torch.load(path, weights_only=False)
    return rows


def crops(rows, gen, device):
    feats, target = [], []
    for i in torch.randint(len(rows), (BATCH,), generator=gen).tolist():
        f, s = rows[i]["features"], rows[i]["sharp"]
        r = int(torch.randint(f.shape[1] - CROP + 1, (1,), generator=gen))
        c = int(torch.randint(f.shape[2] - CROP + 1, (1,), generator=gen))
        feats.append(f[:, r : r + CROP, c : c + CROP])
        target.append(s[r : r + CROP, c : c + CROP].permute(2, 0, 1))
    return torch.stack(feats).float().to(device), torch.stack(target).float().div(255).to(device)


@torch.no_grad()
def held_psnr(model, rows, device):
    out = {"clean": [], "perturbed": [], "delta_clean": [], "delta_perturbed": []}
    for r in rows:
        f = r["features"][None].float().to(device)
        ref = r["sharp"].numpy()
        refined = gyroblur_metrics(model(f)[0].cpu(), ref)["psnr_db"]
        base = gyroblur_metrics(f[0, :3].cpu(), ref)["psnr_db"]
        kind = "clean" if r["clean"] else "perturbed"
        out[kind].append(refined)
        out[f"delta_{kind}"].append(refined - base)
    return {k: float(np.mean(v)) if v else None for k, v in out.items()}


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(0)
    rows, held = load(args.data, "train"), load(args.data, "held")
    model = Model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / args.steps))
    )
    gen = torch.Generator().manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    losses, tick = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        feats, target = crops(rows, gen, device)
        loss = F.l1_loss(model(feats), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % args.log_every == 0 or step == args.steps:
            log = {
                "step": step,
                "train_l1": float(np.mean(losses)),
                "s_per_step": (time.perf_counter() - tick) / step,
            }
            log |= (
                {f"held_{k}": v for k, v in held_psnr(model, held, device).items()} if held else {}
            )
            print("LOG", json.dumps(log), flush=True)
            losses = []
    torch.save(
        {"state": model.state_dict(), "arch": ARCH, "steps": args.steps}, args.out / "last.pt"
    )
    print("TRAIN_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("samples")
    s.add_argument("--split", choices=("train", "held"), required=True)
    s.add_argument("--frames", type=int, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--part", default="0/1")
    s.add_argument("--limit", type=int, default=SHARD, help="smoke: samples per shard")
    s.add_argument("--base", choices=("e1", "gB8"), default="e1")
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--log-every", type=int, default=LOG_EVERY)
    t.add_argument("--base", choices=("e1", "gB8"), default="e1")
    t.add_argument("--arm", choices=("refiner", "adapter"), default="refiner")
    g = sub.add_parser("gate")
    g.add_argument("--data", type=Path, required=True)
    g.add_argument("--ckpt", type=Path, required=True)
    g.add_argument("--record", type=Path)
    args = parser.parse_args()
    if args.cmd == "samples":
        samples(args)
    elif args.cmd == "gate":
        gate(args)
    else:
        train_e1(args) if args.base == "e1" else train(args)


if __name__ == "__main__":
    main()
