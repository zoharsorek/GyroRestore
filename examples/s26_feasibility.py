#!/usr/bin/env python3
"""019 §26 feasibility gate (pre-registered; local MPS, synthetic only): do the Stage 3 inputs
predict the noise-free model error at all?

Samples: sharp x_gt of V1 calibration frames 0–7 (A2 frames; gate frames 9–20 unused) × 4 seeded
H perturbations. y = clip(H_true x_gt + n), n ~ N(0, NOISE²); H_true = the frame's gyro operator,
H_used = H_true with t_d ~ U(±20 ms) and per-axis bias ~ N(0, 0.01 rad/s). Target ē² = 3×3 mean of
the channel-mean of (clip(H_used x_gt) − clip(H_true x_gt))². Inputs: 3×3 mean of |r_k|², with
r_k = H_used x̂_k − y at the iterate entering stage k ∈ {1, 2, 3} (method path + S2a), and
PSF-length(H_used) × |∇y|. Spearman ρ per sample on support pixels (≤ 200k, seeded).
Gate: if the best input's median ρ < 0.3, STOP.

    python examples/s26_feasibility.py --root V1CAL_DIR --out reports/s26/feasibility.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, stats

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from s_fair_eval import light_y  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

FRAMES, DRAWS = range(8), 4
TD_MS, BIAS, NOISE, CLIP = 20.0, 0.01, 0.01, 0.98
STAGES, PIXELS, GATE = (1, 2, 3), 200_000, 0.3


class Stop(Exception):
    pass


def box(a):
    return ndimage.uniform_filter(a, 3)


def psf_length(frame, nuisance):
    """Per-pixel trajectory length (px) of the sampling points over the exposure poses."""
    h, _ = frame.homographies(nuisance, None)
    rows, cols = frame.shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    p = np.stack([xx, yy, np.ones_like(xx)]).reshape(3, -1)
    pts = [(m := hi.numpy() @ p)[:2] / m[2] for hi in h]
    steps = sum(np.hypot(*(b - a)) for a, b in zip(pts, pts[1:], strict=False))
    return steps.reshape(rows, cols)


def spearman(a, b, support, rng):
    idx = np.flatnonzero(support)
    if idx.size > PIXELS:
        idx = rng.choice(idx, PIXELS, replace=False)
    return float(stats.spearmanr(a.ravel()[idx], b.ravel()[idx])[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    rows = []
    for i in FRAMES:
        pick = picks[i]
        frame = gate_g.Frame(args.root / "GyroVD_Syn_train" / pick["video"], pick["index"], device)
        zero = torch.zeros(7, dtype=torch.float64)
        h_true = frame.operator(zero, None)
        clean_true = h_true.forward(frame.x).clamp(0, 1)
        for d in range(DRAWS):
            rng = random.Random(f"s26-feas-{i}-{d}")
            nuisance = zero.clone()
            nuisance[0] = rng.uniform(-TD_MS, TD_MS) / 1e3
            bias = [rng.gauss(0, BIAS) for _ in range(3)]
            nuisance[1:4] = torch.tensor(bias, dtype=torch.float64)
            gen = torch.Generator().manual_seed(1000 * i + d)
            noise = torch.randn(frame.x.shape, generator=gen).to(device) * NOISE
            y = (clean_true + noise).clamp(0, 1)
            h_used = frame.operator(nuisance, None)
            e2 = (h_used.forward(frame.x).clamp(0, 1) - clean_true).square().mean(0)
            e2 = box(e2.cpu().numpy().astype(np.float64))
            y_np = y.permute(1, 2, 0).cpu().numpy()
            valid = (h_used.mask & h_true.mask).cpu().numpy()
            support = valid & ~light_y(y.permute(1, 2, 0).cpu())
            sigma = max(blind_sigma(y_np, support), FLOOR)
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            sat = (y >= CLIP).any(0, keepdim=True) & h_used.mask.to(device) & ~mask[:1]
            iterates = []

            def den(z, s, iterates=iterates):
                out = gamma_denoise(dru, z, s, sigma_map=False, passthrough="high")
                iterates.append(out)
                if len(iterates) == max(STAGES):
                    raise Stop
                return out

            try:
                with torch.no_grad():
                    restore_pnp(y, h_used.forward, h_used.adjoint, den, noise_sigma=sigma,
                                mask=mask, saturated=sat.expand_as(y).contiguous(),
                                clip_level=CLIP)  # fmt: skip
            except Stop:
                pass
            r_rng = np.random.default_rng(1000 * i + d)
            row = {"video": pick["video"], "index": pick["index"], "draw": d,
                   "t_d_ms": float(nuisance[0]) * 1e3, "bias": nuisance[1:4].tolist(),
                   "e2_mean": float(e2[support].mean()), "sigma": sigma}  # fmt: skip
            with torch.no_grad():
                for k in STAGES:
                    r2 = (h_used.forward(iterates[k - 1]) - y).square().mean(0).cpu().numpy()
                    row[f"rho_r{k}"] = spearman(box(r2.astype(np.float64)), e2, support, r_rng)
            lum = y_np.mean(2).astype(np.float64)
            grad = np.hypot(ndimage.sobel(lum, 0), ndimage.sobel(lum, 1)) / 8
            proxy = box(psf_length(frame, nuisance) * grad)
            row["rho_psf_grad"] = spearman(proxy, e2, support, r_rng)
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)
    keys = [f"rho_r{k}" for k in STAGES] + ["rho_psf_grad"]
    medians = {k: float(np.median([r[k] for r in rows])) for k in keys}
    best = max(medians, key=medians.get)
    frames = sorted({r["video"] for r in rows})
    per_frame = {k: {v: float(np.median([r[k] for r in rows if r["video"] == v])) for v in frames}
                 for k in keys}  # fmt: skip
    min_frame = {k: min(per_frame[k].values()) for k in keys}  # clustered: 8 frames × 4 draws
    result = {"rows": rows, "median": medians, "best": best, "per_frame_median": per_frame,
              "min_frame_median": min_frame,
              "pass": medians[best] >= GATE, "gate": GATE,
              "settings": {"td_ms": TD_MS, "bias": BIAS, "noise": NOISE,
                           "pixels": PIXELS}}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"median": medians, "min_frame": min_frame, "best": best,
                      "pass": result["pass"]}))  # fmt: skip


if __name__ == "__main__":
    main()
