#!/usr/bin/env python3
"""019 §26 feasibility run 2 (GATE; pre-registered before output; local MPS, synthetic only).

Samples: sharp x_gt of V1 A2 frames 0–7 × 5 draws: draw 0 clean (H_used = H_true), draws 1–4 from
the frozen ranges (gyrorestore.perturb). World: H_true from OIS-scaled rates, nominal K; plus a
moving object. Model: H_used from noisy/biased rates, t_d, pivot/focal on K.
y = clip(obj(H_true x) + n), n ~ N(0, 0.01²); ē² = 3×3 mean of the channel mean of
(clip(H_used x) − clip(obj(H_true x)))².

Inputs: 3×3 mean |r_k|², k ∈ {1, 2, 3} (method path + S2a), and L·|∇y| (L = PSF length of H_used).
Checks:
  within    median per-sample Spearman(input, ē²) on support, perturbed samples only (≥ 0.3)
  magnitude Spearman across all 40 samples of support-mean(input) vs support-mean(ē²) (≥ 0.3)
  clean     fraction of target w* < 0.5 and of T5 w < 0.5 on the clean samples
T5 κ: least squares of w = 1/(1 + (κ L |∇y|)²) to w* = σ²/(σ² + ē²) (σ = the solver's σ), pooled.

    python examples/s26_feasibility2.py --root V1CAL_DIR --out reports/s26/feasibility2.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from s26_feasibility import CLIP, GATE, NOISE, PIXELS, STAGES, Stop, box, spearman  # noqa: E402
from s_fair_eval import light_y  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore import perturb  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

FRAMES, DRAWS, FIT_PIXELS = range(8), 5, 20_000


def homographies(frame, rates, k, nuisance):
    return exposure_homographies(frame.times, rates, k, frame.start, frame.end,
                                 samples=frame.poses, camera_from_imu=frame.align,
                                 nuisance=nuisance)  # fmt: skip


def operator(frame, h):
    return MotionBlur(h[0].float().to(frame.device), h[1].float().to(frame.device), frame.shape)


def psf_length(h, shape):
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    p = np.stack([xx, yy, np.ones_like(xx)]).reshape(3, -1)
    pts = [(m := hi.numpy() @ p)[:2] / m[2] for hi in h]
    return sum(np.hypot(*(b - a)) for a, b in zip(pts, pts[1:], strict=False)).reshape(rows, cols)


def t5(kappa, proxy):
    return 1 / (1 + (kappa * proxy) ** 2)


T5_KAPPA = 1.0802318857448392  # fixed by run 2 (1a27fc8), before any real-data output


def t5_weight(homographies, y):
    """019 §26 T5 edge-regulariser control: 1×H×W weight from L·|∇y| (as in this run's proxy)."""
    lum = y.mean(0).cpu().numpy().astype(np.float64)
    grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1)) / 8
    proxy = box(psf_length(homographies.cpu().double(), lum.shape) * grad)
    return torch.from_numpy(t5(T5_KAPPA, proxy)).to(y.device, y.dtype)[None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--frames", type=int, nargs="*", default=list(FRAMES))
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    rows, fit = [], []
    for i in args.frames:
        pick = picks[i]
        frame = gate_g.Frame(args.root / "GyroVD_Syn_train" / pick["video"], pick["index"], device)
        zero = torch.zeros(7, dtype=torch.float64)
        for d in range(DRAWS):
            rng = random.Random(f"s26-feas2-{i}-{d}")
            height, width = frame.shape
            p = perturb.sample(rng, width, height, clean=d == 0)
            gen = torch.Generator().manual_seed(2000 * i + d)
            h_true = homographies(frame, perturb.world_rates(frame.rates, p), frame.k, zero)
            rates, k, nuisance = perturb.model_inputs(frame.rates, frame.k, p, gen)
            h_used = homographies(frame, rates, k, nuisance)
            op_true, op_used = operator(frame, h_true), operator(frame, h_used)
            world = perturb.add_object(op_true.forward(frame.x), p).clamp(0, 1)
            noise = torch.randn(frame.x.shape, generator=gen).to(device) * NOISE
            y = (world + noise).clamp(0, 1)
            e2 = (op_used.forward(frame.x).clamp(0, 1) - world).square().mean(0)
            e2 = box(e2.cpu().numpy().astype(np.float64))
            y_np = y.permute(1, 2, 0).cpu().numpy()
            valid = (op_used.mask & op_true.mask).cpu().numpy()
            support = valid & ~light_y(y.permute(1, 2, 0).cpu())
            sigma = max(blind_sigma(y_np, support), FLOOR)
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            sat = (y >= CLIP).any(0, keepdim=True) & op_used.mask.to(device) & ~mask[:1]
            iterates = []

            def den(z, s, iterates=iterates):
                out = gamma_denoise(dru, z, s, sigma_map=False, passthrough="high")
                iterates.append(out)
                if len(iterates) == max(STAGES):
                    raise Stop
                return out

            try:
                with torch.no_grad():
                    restore_pnp(y, op_used.forward, op_used.adjoint, den, noise_sigma=sigma,
                                mask=mask, saturated=sat.expand_as(y).contiguous(),
                                clip_level=CLIP)  # fmt: skip
            except Stop:
                pass
            lum = y_np.mean(2).astype(np.float64)
            grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1)) / 8
            proxy = box(psf_length(h_used[0], frame.shape) * grad)
            inputs = {"psf_grad": proxy}
            with torch.no_grad():
                for s in STAGES:
                    r2 = (op_used.forward(iterates[s - 1]) - y).square().mean(0).cpu().numpy()
                    inputs[f"r{s}"] = box(r2.astype(np.float64))
            r_rng = np.random.default_rng(2000 * i + d)
            clean = p == perturb.Perturbation()
            row = {"video": pick["video"], "index": pick["index"], "draw": d, "clean": clean,
                   "t_d_ms": p.t_d * 1e3, "pivot": list(p.pivot), "focal": p.focal, "ois": p.ois,
                   "object": bool(p.obj), "sigma": sigma,
                   "e2_mean": float(e2[support].mean())}  # fmt: skip
            for name, a in inputs.items():
                row[f"mean_{name}"] = float(a[support].mean())
                if not clean:
                    row[f"rho_{name}"] = spearman(a, e2, support, r_rng)
            target = sigma**2 / (sigma**2 + e2)
            row["target_lt_0.5"] = float((target[support] < 0.5).mean())
            idx = r_rng.choice(np.flatnonzero(support), min(FIT_PIXELS, int(support.sum())), False)
            fit.append((proxy.ravel()[idx], target.ravel()[idx], clean))
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)
    names = ["psf_grad"] + [f"r{s}" for s in STAGES]
    perturbed = [r for r in rows if not r["clean"]]
    within = {n: float(np.median([r[f"rho_{n}"] for r in perturbed])) for n in names}
    e2_means = [r["e2_mean"] for r in rows]
    magnitude = {n: float(stats.spearmanr([r[f"mean_{n}"] for r in rows], e2_means)[0])
                 for n in names}  # fmt: skip
    proxy_all = np.concatenate([f[0] for f in fit])
    target_all = np.concatenate([f[1] for f in fit])
    best = optimize.minimize_scalar(
        lambda lk: float(np.mean((t5(np.exp(lk), proxy_all) - target_all) ** 2)),
        bounds=(-20, 10), method="bounded",
    )  # fmt: skip
    kappa = float(np.exp(best.x))
    clean_t5 = [float((t5(kappa, f[0]) < 0.5).mean()) for f in fit if f[2]]
    passing = [n for n in names if within[n] >= GATE and magnitude[n] >= GATE]
    result = {"rows": rows, "within_median_rho": within, "magnitude_rho": magnitude,
              "passing_inputs": passing, "pass": bool(passing), "gate": GATE,
              "t5": {"kappa": kappa, "mse": float(best.fun),
                     "clean_frac_w_lt_0.5": float(np.mean(clean_t5)) if clean_t5 else None},
              "clean_target_lt_0.5": [r["target_lt_0.5"] for r in rows if r["clean"]],
              "settings": {"frames": args.frames, "draws": DRAWS, "noise": NOISE,
                           "pixels": PIXELS, "fit_pixels": FIT_PIXELS}}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("within_median_rho", "magnitude_rho",
                                             "passing_inputs", "t5")}))  # fmt: skip


if __name__ == "__main__":
    main()
