#!/usr/bin/env python3
"""Does a 300-step CG cap fix the stage-1 non-convergence seen in h_restoration_check?

h_restoration_check had 5/128 unconverged solves per arm, one in each of the five
lowest-sigma cases, in both arms alike. Predicted mechanism: DPIR's stage-1 penalty
alpha_1 = 0.23 sigma^2 / (49/255)^2 is smallest there, and masked pixels leave Hessian
eigenvalues at alpha, so kappa ~ 1/alpha ~ 1,150 needs ~200 CG iterations against a cap
of 100. Fix order (PROGRESS 7.1): raise the cap first; Jacobi only if a masked test shows
fewer iterations; a rho floor last, as a declared deviation.

RULE, fixed before the first run:

  Cases     exactly the five: 002200, 002567, 002933, 003667, 004400 (training split),
            built as in h_restoration_check: the new H, the same seeded RSBlur input, the
            same data mask and the per-case oracle sigma.
  Arms      cap 100 (reproduces the failure) and cap 300. rtol 1e-5 unchanged.
  Logged    per stage: rho, iterations, residual norm, converged. Plus PSNR and wall time.
  VERDICT   CAP300_FIXES if every one of the 40 cap-300 solves converges, and the failing
            stage at cap 100 is stage 1 in every case (confirming the mechanism).
            MECHANISM_DIFFERS if cap 300 converges but a failure sat elsewhere. Otherwise
            NOT_FIXED, which moves on to the masked Jacobi test.

    uv run --frozen python examples/cg_cap_check.py --checkpoint /path/to/drunet_gray.pth
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import rsblur
from gyrorestore.benchmark import LUMA, K
from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.metrics import image_metrics
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import restore_pnp, schedule

CASES = ("002200", "002567", "002933", "003667", "004400")
CAPS = (100, 300)


def run(root, checkpoint, device, output):
    root = Path(root)
    sharp_dir, blur_dir, sat_dir = (root / f"train/{d}" for d in ("sharp", "avg_blur", "sat_mask"))
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    read = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255  # noqa: E731
    mats, dev = rsblur.matrices(), torch.device(device)
    model = load_drunet(checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
    k = torch.tensor(K, dtype=torch.float64)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    results = []
    for case in CASES:
        sharp, clean, sat = (read(d / f"{case}.png") for d in (sharp_dir, blur_dir, sat_dir))
        shape, s = clean.shape[:2], starts[int(case) - 1]
        times = torch.tensor((stream_t[s : s + 11] - stream_t[s]) * 1e-9, dtype=torch.float64)
        gyro = torch.tensor(stream_w[s : s + 11], dtype=torch.float64)
        n = pose_count(times, gyro, k, 0.0, float(times[-1]), shape)
        h, w = exposure_homographies(times, gyro, k, 0.0, float(times[-1]), samples=n)
        cpu_op = MotionBlur(h.float(), w.float(), shape)
        data_mask = cpu_op.mask & ~torch.from_numpy(sat.max(axis=-1) > 0)
        draw = rsblur.sample(np.random.default_rng(int(case)))
        g = torch.Generator().manual_seed(int(case))
        noisy = rsblur.synthesize(torch.from_numpy(clean), torch.from_numpy(sat), draw, mats, g)
        y_clean = torch.from_numpy(clean @ LUMA)
        y = torch.from_numpy(noisy.numpy() @ LUMA)
        sigma = float((y - y_clean)[data_mask].square().mean().sqrt())
        op = MotionBlur(cpu_op.homographies.to(dev), cpu_op.weights.to(dev), shape,
                        mask=cpu_op.mask.to(dev))  # fmt: skip
        truth = torch.from_numpy(sharp @ LUMA)[None]
        rhos, _ = schedule(sigma, 8)
        for cap in CAPS:
            started = time.perf_counter()
            out = restore_pnp(
                y[None].to(dev), op.forward, op.adjoint, lambda x, sg: denoise(model, x, sg),
                noise_sigma=sigma, cg_steps=cap, mask=data_mask[None].to(dev),
            )  # fmt: skip
            row = {
                "case": case, "cap": cap, "oracle_sigma": sigma, "poses": n,
                "psnr": image_metrics(out.image.cpu(), truth, cpu_op.mask[None])["psnr_db"],
                "seconds": time.perf_counter() - started,
                "stages": [
                    {"stage": i + 1, "rho": float(r), "iterations": sv.iterations,
                     "residual": sv.residual_norm, "converged": sv.converged}
                    for i, (r, sv) in enumerate(zip(rhos, out.solves, strict=True))
                ],
            }  # fmt: skip
            results.append(row)
            with partial.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            failed = [st["stage"] for st in row["stages"] if not st["converged"]]
            print(case, cap, f"psnr {row['psnr']:.3f}", "failed stages", failed, flush=True)
    by_cap = {c: [r for r in results if r["cap"] == c] for c in CAPS}
    all_300 = all(st["converged"] for r in by_cap[300] for st in r["stages"])
    fail_100 = [st["stage"] for r in by_cap[100] for st in r["stages"] if not st["converged"]]
    if all_300 and fail_100 and set(fail_100) == {1}:
        verdict = "CAP300_FIXES"
    elif all_300:
        verdict = "MECHANISM_DIFFERS"
    else:
        verdict = "NOT_FIXED"
    report = {"verdict": verdict, "cap100_failed_stages": fail_100,
              "cap300_all_converged": all_300, "runs": results}  # fmt: skip
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", default="reports/cg-cap-check.json")
    args = parser.parse_args()
    run(args.root, args.checkpoint, args.device, args.output)
