#!/usr/bin/env python3
"""019 §73 B2: robust heteroscedastic saturation-aware DPIR data term (pre-registered 1d4f2f7,
amended bd266a4).

  g0         noise-level-function validation on the 17 dev crops (B1's 8 at R4, B1b's 9 at R4):
             estimated σ(μ) vs the realised replay noise RMS in ±2.5 % intensity bands at the
             25/50/75 % quantiles of the clean intensity; a crop passes iff all three are within
             ±30 % (channel mean); G0 passes iff ≥ 80 % of crops pass
  g1         the 51 held-out B1b crops at R4: DPIR baseline (R0 and R4) vs B2 full; GyroDeblurNet
             descriptive
  ablations  the 17 dev crops at R4: baseline, (a), (a)+(b), (a)+(b)+(c)

    python examples/s73_b2.py g0 --out DIR [--highpass box5|laplacian]
    python examples/s73_b2.py g1|ablations --out DIR --highpass H [--device mps] [--cases ...]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s72_b1b as b1b  # noqa: E402
from s67_bundle import load_case  # noqa: E402
from s68_controls import masks, measures  # noqa: E402
from s71_phase0 import gdn_field  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore import gyrodeblur, hprime, rsblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, noise_level_function, noise_map, restore_pnp  # noqa: E402

BUNDLE = Path("../artifacts/forward-attribution-v1")
B1_CASES = [2515, 3514, 3568, 3582, 3699, 3873, 3917, 3974]
B1B_SEEN = [4288, 2991, 4888, 2995, 1512, 2171, 1481, 4897, 1954]
FLOOR, SAT = 0.005, 0.98


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dev_crop(case, stream, mats):
    """(y = R4, clean = deterministic, X, poses, masses, support) for a dev crop."""
    if case in B1_CASES:
        d = load_case(BUNDLE, case)
        r = d["operators"]["R1_81"]
        return (d["stages"]["actual_cached_y"].float(), d["stages"]["deterministic_with_sat"],
                d["X"], r["poses"], r["masses"])  # fmt: skip
    it = next(c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] == case)
    h, w, _, im = b1b.build(case, it["top"], it["left"], stream, mats)
    return im["R3"].half().float(), im["R2b"], im["X"], h.float(), w.float()


def g0(args, stream, mats):
    rows = {}
    for case in B1_CASES + B1B_SEEN:
        y, clean, _, poses, masses = dev_crop(case, stream, mats)
        support = MotionBlur(poses, masses, (384, 384), cache_entries=0).mask
        a, b = noise_level_function(y, support, highpass=args.highpass)
        noise = (y - clean.float()).double()
        cm = clean.double().mean(0)
        ok = support & (clean.amax(0) < SAT) & (clean.amin(0) > 0)
        vals = cm[ok].numpy()
        checks = {}
        for q in (0.25, 0.5, 0.75):
            lo, hi = np.quantile(vals, [q - 0.025, q + 0.025])
            band = ok & (cm >= lo) & (cm <= hi)
            realised = float(noise[:, band].square().mean().sqrt())
            mu = clean.double()[:, band].mean(1).numpy()
            est = float(np.mean(np.sqrt(np.maximum(a * mu + b, 0))))
            checks[str(q)] = dict(estimated=est, realised=realised, ratio=est / realised)
        passed = all(0.7 <= c["ratio"] <= 1.3 for c in checks.values())
        rows[case] = dict(a=a.tolist(), b=b.tolist(), checks=checks, passed=passed)
        print(f"G0 {case} " + " ".join(f"{q}:{c['ratio']:.2f}" for q, c in checks.items())
              + f" {'PASS' if passed else 'fail'}", flush=True)  # fmt: skip
    n = sum(r["passed"] for r in rows.values())
    out = dict(highpass=args.highpass, crops=rows, passed_crops=n, total=len(rows),
               g0_pass=n >= 0.8 * len(rows))  # fmt: skip
    path = Path(args.out) / f"g0_{args.highpass}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")
    print("G0", args.highpass, f"{n}/{len(rows)}", "PASS" if out["g0_pass"] else "FAIL", flush=True)


def edge_mask(x, score):
    """Auditor guard: top-10 % |∇x_sharp| inside the score region, dilated 2 px."""
    g = _grad_energy(x)
    thr = torch.quantile(g[score], 0.9)
    m = (g >= thr) & score
    return torch.nn.functional.max_pool2d(m.float()[None, None], 5, 1, 2)[0, 0].bool() & score


def _grad_energy(img):
    dx = torch.zeros_like(img)
    dy = torch.zeros_like(img)
    dx[:, :, :-1] = img[:, :, 1:] - img[:, :, :-1]
    dy[:, :-1, :] = img[:, 1:, :] - img[:, :-1, :]
    return (dx.square() + dy.square()).mean(0)


def edge_relative(out, x, edges):
    """Edge gradient energy of the output relative to the sharp reference."""
    return float(_grad_energy(out.double())[edges].mean() / _grad_energy(x.double())[edges].mean())


def restore(y, op, dru, support, mode, highpass):
    """mode: baseline | a | ab | abc. Returns (image, info)."""
    den = lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)  # noqa: E731
    dev = y.device
    yc = y.cpu()
    light = torch.from_numpy(light_y(yc.permute(1, 2, 0)))
    kw = dict(stages=8, cg_steps=1500, rtol=1e-6)
    if mode == "baseline":
        mask = support & ~light
        sigma = max(blind_sigma(yc.permute(1, 2, 0).numpy(), mask.numpy()), FLOOR)
        res = restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma,
                          mask=mask.to(dev)[None].expand_as(y).contiguous(), **kw)  # fmt: skip
        return res, dict(sigma=sigma)
    a, b = noise_level_function(yc, support, highpass=highpass)
    smap = noise_map(yc, a, b)
    sigma_ref = float(np.quantile(smap[:, support].numpy(), 0.05))
    if mode == "abc":
        sat_px = (yc >= SAT).any(0)
        mask = (support & ~sat_px)[None].expand_as(yc)
        saturated = (support & sat_px)[None].expand_as(yc)
        extra = dict(saturated=saturated.to(dev).contiguous(), clip_level=SAT)
    else:
        mask, extra = (support & ~light)[None].expand_as(yc), {}
    if mode in ("ab", "abc"):
        extra["robust_sigmas"] = 3.0
    res = restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma_ref,
                      mask=mask.to(dev).contiguous(), noise_map=smap.to(dev),
                      **extra, **kw)  # fmt: skip
    info = dict(sigma_ref=sigma_ref, a=a.tolist(), b=b.tolist())
    if res.robust is not None:
        info["irls_share_below_half"] = float((res.robust[0].cpu() < 0.5)[support].float().mean())
    return res, info


def run(args, stream, mats):
    dev = torch.device(args.device)
    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    all_crops = json.loads(b1b.CROPS.read_text())["crops"]
    if args.mode == "g1":
        items = [c for c in all_crops if c["case"] not in B1B_SEEN]
        modes = ("baseline", "abc")
    else:
        items = [dict(case=c, group=None) for c in B1_CASES + B1B_SEEN]
        modes = ("baseline", "a", "ab", "abc")
    if args.cases:
        items = [c for c in items if c["case"] in args.cases]
    out = Path(args.out)
    done = set()
    if (out / "rows.jsonl").exists():
        done = {json.loads(line)["case"] for line in (out / "rows.jsonl").read_text().splitlines()}
    with open(out / "rows.jsonl", "a") as fh:
        for it in items:
            case = it["case"]
            if case in done:
                continue
            y, _, x, poses, masses = dev_crop(case, stream, mats) if (
                case in B1_CASES + B1B_SEEN) else _held_out(it, stream, mats)  # fmt: skip
            op = MotionBlur(poses.to(dev), masses.to(dev), (384, 384), cache_entries=50_000_000,
                            gather_adjoint=False)  # fmt: skip
            support = op.mask.cpu()
            scopes = masks(x, support)
            rec = dict(case=case, group=it.get("group"), arms={})
            edges = edge_mask(x, scopes["score"])
            tensors = {}
            yd = y.to(dev)
            for mode in modes:
                res, info = restore(yd, op, dru, support, mode, args.highpass)
                img = res.image.cpu()
                rec["arms"][mode] = dict(info, converged=all(s.converged for s in res.solves),
                                         edge_rel=edge_relative(img, x, edges),
                                         **measures(img, x, scopes))  # fmt: skip
                tensors[mode] = img.half()
            if args.mode == "g1":  # T1: baseline at R0 = H·X
                hx = op.forward(x.to(dev))
                res, info = restore(hx, op, dru, support, "baseline", args.highpass)
                rec["arms"]["baseline_R0"] = dict(info, **measures(res.image.cpu(), x, scopes))
                sat = _held_out(it, stream, mats, sat_only=True)
                rec["highlight"] = float((sat.amax(0) > 0)[scopes["score"]].float().mean()) >= 0.001
            g = gyrodeblur.predict(gdn, yd, gdn_field(op, (384, 384)).to(dev)).cpu()
            rec["arms"]["gdn"] = dict(edge_rel=edge_relative(g, x, edges), **measures(g, x, scopes))
            tensors["gdn"] = g.half()
            torch.save(tensors, out / f"{case}.pt")
            Path(f"{out / f'{case}.pt'}.sha256").write_text(sha256(out / f"{case}.pt") + "\n")
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{args.mode.upper()} {case} " + " ".join(
                f"{k}:{v['score']['psnr_unclipped']:.2f}" for k, v in rec["arms"].items()),
                flush=True)  # fmt: skip
    print("B2_DONE", flush=True)


def _held_out(it, stream, mats, sat_only=False):
    h, w, _, im = b1b.build(it["case"], it["top"], it["left"], stream, mats)
    if sat_only:
        return im["sat"]
    return im["R3"].half().float(), im["R2b"], im["X"], h.float(), w.float()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["g0", "g1", "ablations"])
    a.add_argument("--out", required=True)
    a.add_argument("--highpass", default="box5", choices=["box5", "laplacian"])
    a.add_argument("--device", default="mps")
    a.add_argument("--cases", type=int, nargs="*")
    args = a.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    stream, mats = hprime.stream(b1b.ROOT), rsblur.matrices()
    g0(args, stream, mats) if args.mode == "g0" else run(args, stream, mats)


if __name__ == "__main__":
    sys.exit(main())
