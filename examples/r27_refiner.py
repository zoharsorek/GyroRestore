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
train    RefineHead(width 16, encoder (1, 1, 2)); x̂ and y channels enter as clamp(t, 0, 1)^(1/2.2).
         L1 on 256² crops against sharp/255, in the space S PSNR is computed in (the restored image
         as it is clipped and quantised by gyroblur_metrics; no display gamma). AdamW lr 5e-4,
         wd 1e-4, cosine to 0, batch 16, seed 0; the LAST checkpoint ships. Every 200 steps: mean
         train loss and full-frame held-out PSNR (clean / perturbed), monitoring only.

    python examples/r27_refiner.py samples --split train|held --frames N --out DIR [--part i/n]
    python examples/r27_refiner.py train --data DIR --steps 2000 --out DIR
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
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
from head_cache import valid, write  # noqa: E402
from s26_ids import excluded  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream  # noqa: E402
from s_solver_check import DRUNET, ROOT  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.benchmark import K, gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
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
    """Bias + GDN white noise (seeded per draw), then ÷ OIS gain (y fixed: world gain → model)."""
    rates = rates + np.asarray(p.bias)
    if p.white:
        rng = np.random.default_rng(10 * case + draw)
        rates = (
            rates
            + np.asarray(perturb.WHITE_MEAN)
            + rng.standard_normal(rates.shape) * np.asarray(perturb.WHITE_STD)
        )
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


def operator(case, p, starts, st, draw, device):
    s = starts[case - 1]
    t_ns, rates = shifted_rates(st, s, p.t_d)
    h, w = converted(fair_field(case, t_ns, model_rates(rates, p, case, draw))[0], "unshift")
    if p != perturb.Perturbation():
        h = pivot_focal(h, p)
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
            make_sample(c, d, dru, starts, st, mats, device) for c, d in shards[k][: args.limit]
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
        losses.append(float(loss))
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
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--log-every", type=int, default=LOG_EVERY)
    args = parser.parse_args()
    samples(args) if args.cmd == "samples" else train(args)


if __name__ == "__main__":
    main()
