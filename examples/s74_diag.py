#!/usr/bin/env python3
"""019 §74b: residual-ghost classifier (definitions fixed in 019 before output).

validate  single-cause synthetic cases on never-restored B1b crops (model error = R1 on fg ≥ 1 %
          crops; saturation = H·X + saturation only; noise = H·X + replayed noise only), B2 restores
          each, the classifier must label ≥ 70 % per class correctly
real      the R20 B2 outputs (s73 G2): features and labels per scene (read only after validation)

  python examples/s74_diag.py validate --out DIR [--device mps]
  python examples/s74_diag.py real --out DIR --g2 DIR
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import s72_b1b as b1b  # noqa: E402
from s72_fgmask import fg_mask  # noqa: E402
from s73_b2 import B1B_SEEN, restore  # noqa: E402

from gyrorestore import hprime, rsblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

S70 = Path("../artifacts/real-development-stages-v1")
PER_CLASS, SAT = 10, 0.98


def dilate(mask, r):
    return F.max_pool2d(mask.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0


def grad_mag(x):
    m = x.double().mean(0)
    gx, gy = torch.zeros_like(m), torch.zeros_like(m)
    gx[:, :-1] = m[:, 1:] - m[:, :-1]
    gy[:-1, :] = m[1:, :] - m[:-1, :]
    return (gx.square() + gy.square()).sqrt()


def blur_direction(poses, shape):
    h, w = shape
    p = torch.tensor([w / 2, h / 2, 1.0], dtype=torch.float64)
    q = poses.cpu().double() @ p
    q = q[:, :2] / q[:, 2:]
    d = q[-1] - q[0]
    return d / d.norm().clamp_min(1e-9), float(d.norm())


def echo_peak(r, direction, length):
    """Max normalised autocorrelation of r along `direction` at integer lags 3…length."""
    r = (r - r.mean()).double()
    denom = float(r.square().sum())
    best = 0.0
    for lag in range(3, max(4, int(length) + 1)):
        dx, dy = (direction * lag).round().long().tolist()
        a = r[max(dy, 0) : r.shape[0] + min(dy, 0), max(dx, 0) : r.shape[1] + min(dx, 0)]
        b = r[max(-dy, 0) : r.shape[0] + min(-dy, 0), max(-dx, 0) : r.shape[1] + min(-dx, 0)]
        best = max(best, float((a * b).sum()) / denom)
    return best


def features(x_hat, y, op, support):
    r = (op.forward(x_hat.to(op.weights.device)).cpu() - y).double().mean(0)
    r = torch.where(support, r, torch.zeros_like(r))
    e = r.square()
    total = float(e[support].sum())
    g = grad_mag(x_hat)
    strong = g >= torch.quantile(g[support].float(), 0.9).double()
    edge = dilate(strong & support, 3) & support
    flat = (g <= 0.01) & support
    sat = dilate((y >= SAT).any(0), 5) & support
    direction, length = blur_direction(op.homographies, tuple(support.shape))
    cols = np.array_split(np.arange(r.shape[1]), 8)
    bands = [float(e[:, c][support[:, c]].mean()) for c in cols]
    return dict(edge=float(e[edge].sum()) / total, flat=float(e[flat].sum()) / total,
                sat=float(e[sat].sum()) / total, echo=echo_peak(r, direction, length),
                blur_px=length, column_bands=bands)  # fmt: skip


def classify(f):
    model = f["edge"] >= 0.6 and f["echo"] >= 0.3
    noise_sat = f["flat"] >= 0.5 or f["sat"] >= 0.5
    if model and not noise_sat:
        return "model"
    if noise_sat and not model:
        return "noise_sat"
    return "mixed"


def validate(args, dev, dru):
    stream, mats = hprime.stream(b1b.ROOT), rsblur.matrices()
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    random.Random("s74-validate").shuffle(crops)
    want = {"model": [], "saturation": [], "noise": []}
    rows = []
    for it in crops:
        if all(len(v) >= PER_CLASS for v in want.values()):
            break
        h, w, draw, im = b1b.build(it["case"], it["top"], it["left"], stream, mats)
        op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000,
                        gather_adjoint=False)  # fmt: skip
        support = op.mask.cpu()
        hx = op.forward(im["X"].to(dev)).cpu()
        cases = {}
        fg = fg_mask(im["R1"], hx, support)
        if float(fg[support].float().mean()) >= 0.01:
            cases["model"] = im["R1"]
        if float((im["sat"].amax(0) > 0)[support].float().mean()) >= 0.001:
            sat = rsblur.synthesize(hx.permute(1, 2, 0), im["sat"].permute(1, 2, 0), draw, mats,
                                    noise=False)  # fmt: skip
            cases["saturation"] = sat.permute(2, 0, 1)
        cases["noise"] = hx + (im["R3"] - im["R2b"])
        for cls, y in cases.items():
            if len(want[cls]) >= PER_CLASS:
                continue
            y = y.float()
            res, _ = restore(y.to(dev), op, dru, support, "abc", "box5")
            f = features(res.image.cpu(), y, op, support)
            label = classify(f)
            expected = "model" if cls == "model" else "noise_sat"
            row = dict(case=it["case"], cls=cls, label=label, correct=label == expected, **f)
            want[cls].append(row)
            rows.append(row)
            print(f"VAL {it['case']} {cls} -> {label} edge {f['edge']:.2f} flat {f['flat']:.2f} "
                  f"sat {f['sat']:.2f} echo {f['echo']:.2f}", flush=True)  # fmt: skip
    acc = {k: (sum(r["correct"] for r in v) / len(v) if v else None) for k, v in want.items()}
    ok = all(a is not None and a >= 0.7 for a in acc.values())
    out = dict(accuracy=acc, counts={k: len(v) for k, v in want.items()}, validated=ok, rows=rows)
    (Path(args.out) / "validation.json").write_text(json.dumps(out, indent=1) + "\n")
    print("VALIDATION", json.dumps(acc), "PASS" if ok else "NOT VALIDATED", flush=True)


def real(args, dev):
    g2 = Path(args.g2)
    rows = {}
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"]:
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), mask=d["geometric_support"].to(dev),
                        cache_entries=160_000_000)  # fmt: skip
        x_hat = torch.load(g2 / scene / "b2.pt", weights_only=True)["b2"].float()
        f = features(x_hat, y, op, d["geometric_support"])
        rows[scene] = dict(label=classify(f), **f)
        print(f"REAL {scene} -> {rows[scene]['label']}", flush=True)
    tally = {
        k: sum(r["label"] == k for r in rows.values()) for k in ("model", "noise_sat", "mixed")
    }
    (Path(args.out) / "real.json").write_text(json.dumps(dict(tally=tally, scenes=rows), indent=1))
    print("TALLY", tally, flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["validate", "real"])
    a.add_argument("--out", required=True)
    a.add_argument("--g2")
    a.add_argument("--device", default="mps")
    args = a.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    if args.mode == "validate":
        dru = load_drunet(
            b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev
        )
        validate(args, dev, dru)
    else:
        real(args, dev)


if __name__ == "__main__":
    sys.exit(main())
