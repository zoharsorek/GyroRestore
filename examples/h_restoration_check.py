#!/usr/bin/env python3
"""Does the better forward floor carry through to restoration? Old H vs new H, same restorer.

Step 4 of the H rebuild. Everything but the operator is held fixed: the training cases,
the seeded RSBlur-noised input, the valid support, the restorer (frozen DRUNet DPIR), its
schedule and its noise level.

RULE, fixed before the first run (training pairs only):

  Cases     N training pairs, evenly spaced; the input is clean avg_blur plus one seeded
            RSBlur draw per case (seed = case number), luma of linear RGB.
  Old H     upstream generator, slerp-densified to 2 px/sample (the prior default).
  New H     geometry.exposure_homographies over s..s+10, sign +1, t_d = 0, same pose count.
  Restorer  restore_pnp with DRUNet gray, 8 stages, 100 CG steps. noise_sigma is the
            per-case NOISE-ONLY rms (y_noisy - y_clean on the data mask), identical in both
            arms. This is an ORACLE: at test time a blind noise estimate is a separate
            component. Data-term mask = both H's valid support minus sat_mask > 0.
  Metric    PSNR and SSIM of the restored luma against the sharp luma, on both H's common
            valid support (primary) and on the full frame. Primary: mean paired PSNR gain
            (new - old), 4000-draw bootstrap 95 % CI.
  VERDICT   Expected direction: positive, but small, since noise is 71 % of the noisy floor.
            UNDERPOWERED if the CI half-width exceeds 0.1 dB; otherwise HELPS if the CI
            lower bound > 0, HURTS if the upper bound < 0, else NEUTRAL. Solves that do not
            converge are recorded, not dropped.
  Scope     luma of stored linear RGB with a gray prior: a relative H comparison, NOT
            comparable to the published RGB 27.28 dB. A one-case smoke (000001: old 18.51,
            new 19.54 dB, fixed sigma 0.0198) ran before this rule was committed.

    uv run --frozen python examples/h_restoration_check.py --root data/GyroBlur-Synth \
        --checkpoint /path/to/drunet_gray.pth --limit 16 --device mps
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from gyrorestore import rsblur
from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies
from gyrorestore.metrics import image_metrics
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import restore_pnp

SPACING = 2.0


def verdict(gains, seed=0, half_width=None):
    g = np.asarray(gains)
    rng = np.random.default_rng(seed)
    draws = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(4000)]
    ci = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    call = "HELPS" if ci[0] > 0 else "HURTS" if ci[1] < 0 else "NEUTRAL"
    if half_width is not None and (ci[1] - ci[0]) / 2 > half_width:
        call = "UNDERPOWERED"
    return {"mean": float(g.mean()), "ci95": ci, "positive_share": float((g > 0).mean()),
            "verdict": call}  # fmt: skip


def run(root, checkpoint, limit, device, output):
    root = Path(root)
    sharp_dir, blur_dir, sat_dir = (root / f"train/{d}" for d in ("sharp", "avg_blur", "sat_mask"))
    found = sorted(p.stem for p in listing(sharp_dir.glob("*.png")) if (blur_dir / p.name).exists())
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    read = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255  # noqa: E731
    mats, dev = rsblur.matrices(), torch.device(device)
    model = load_drunet(checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
    results = []
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    for case in ids:
        sharp, clean, sat = (read(d / f"{case}.png") for d in (sharp_dir, blur_dir, sat_dir))
        shape, s = clean.shape[:2], starts[int(case) - 1]
        old = generate(stream_t[s : s + 11], stream_w[s : s + 11], K, shape).operator(
            spacing=SPACING, intrinsics=K
        )
        times = torch.tensor((stream_t[s : s + 11] - stream_t[s]) * 1e-9, dtype=torch.float64)
        h, w = exposure_homographies(
            times, torch.tensor(stream_w[s : s + 11], dtype=torch.float64),
            torch.tensor(K, dtype=torch.float64), 0.0, float(times[-1]), samples=len(old.weights),
        )  # fmt: skip
        new = MotionBlur(h.float(), w.float(), shape)
        common = old.mask & new.mask
        data_mask = common & ~torch.from_numpy(sat.max(axis=-1) > 0)
        draw = rsblur.sample(np.random.default_rng(int(case)))
        g = torch.Generator().manual_seed(int(case))
        noisy = rsblur.synthesize(torch.from_numpy(clean), torch.from_numpy(sat), draw, mats, g)
        y = torch.from_numpy(noisy.numpy() @ LUMA)[None].to(dev)
        truth = torch.from_numpy(sharp @ LUMA)[None]
        sigma = float(
            (torch.from_numpy(noisy.numpy() @ LUMA) - torch.from_numpy(clean @ LUMA))[data_mask]
            .square()
            .mean()
            .sqrt()
        )
        full = torch.ones_like(common)[None]
        row = {"case": case, "iso_shot": draw.shot, "oracle_sigma": sigma}
        for name, op in (("old", old), ("new", new)):
            op = MotionBlur(op.homographies.to(dev), op.weights.to(dev), shape, mask=common.to(dev))
            out = restore_pnp(
                y, op.forward, op.adjoint, lambda x, sg: denoise(model, x, sg),
                noise_sigma=sigma, mask=data_mask[None].to(dev),
            )  # fmt: skip
            restored = out.image.cpu()
            row[f"{name}_psnr"] = image_metrics(restored, truth, common[None])["psnr_db"]
            row[f"{name}_psnr_full"] = image_metrics(restored, truth, full)["psnr_db"]
            row[f"{name}_ssim"] = float(
                structural_similarity(
                    np.clip(restored[0].numpy(), 0, 1), truth[0].numpy(), data_range=1.0
                )
            )
            row[f"{name}_nonconverged"] = sum(not r.converged for r in out.solves)
        results.append(row)
        with Path(output).with_suffix(".partial.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")  # survives an interrupted run
        print(case, f"old {row['old_psnr']:.3f} new {row['new_psnr']:.3f}", flush=True)
    psnr_gain = [r["new_psnr"] - r["old_psnr"] for r in results]
    full_gain = [r["new_psnr_full"] - r["old_psnr_full"] for r in results]
    ssim_gain = [r["new_ssim"] - r["old_ssim"] for r in results]
    report = {
        "cases": len(ids), "noise_sigma": "per-case oracle (noise-only rms)",
        "psnr_gain": verdict(psnr_gain, half_width=0.1),
        "psnr_gain_full_frame": verdict(full_gain), "ssim_gain": verdict(ssim_gain),
        "mean_psnr": {k: float(np.mean([r[f"{k}_psnr"] for r in results])) for k in ("old", "new")},
        "nonconverged_total": {
            k: int(sum(r[f"{k}_nonconverged"] for r in results)) for k in ("old", "new")
        },
        "per_case": results,
    }  # fmt: skip
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", default="reports/h-restoration-check.json")
    args = parser.parse_args()
    run(args.root, args.checkpoint, args.limit, args.device, args.output)
