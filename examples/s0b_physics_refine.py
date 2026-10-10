#!/usr/bin/env python3
"""S0(b): does a zero-training physics refinement improve GyroDeblurNet's output?

Non-confirmatory development on the S dev split. GyroDeblurNet was trained on every S
training image, dev included, so it sits at its training fit here and a null result is
weak evidence (biased AGAINST refinement; 002 Amendment 2 part 1, B3).

PROTOCOL, fixed before any S0(a) result was read (auditor review, 10 October 2026):

  Cases     the 60 IDs of reports/s0a-subsample.json; the "noisy" condition of S0(a)
            (the same seeded RSBlur draw per case).
  x0        GyroDeblurNet's output (official checkpoint, MPS, released generator on the raw
            gyro, field passed twice). Cached per case as .npy outside Git, with its SHA-256
            recorded, so every arm starts from the identical x0.
  Schedule  K = 4. sigma_y = pnp.blind_sigma(y) over the data-term support (A4, D1).
            sigma_start = max(11/255, sigma_y), from GyroDeblurNet's PUBLISHED test PSNR
            (27.28 dB -> RMSE 0.0433 ~ 11/255), not from dev data. Levels log-spaced from
            sigma_start to sigma_y (constant sigma_y if sigma_y >= 11/255);
            rho_k = 0.23 max(sigma_y, 0.001)^2 / sigma_k^2 (pnp.schedule).
  Arms      physics:    restore_pnp(y, H, initial=x0, stages=4, start_sigma=sigma_start),
                        colour DRUNet, CG cap 300, rtol 1e-5, support mask (A2).
            prior-only: the same x0 and levels, 4 DRUNet steps, NO data step (B4 analogue).
            Both are composited: their result on the data-term support, x0 elsewhere.
  Metric    as S0(a): official byte-domain full-frame PSNR/SSIM, and PSNR over the
            partition support / border (outside H's valid mask) / light minus border.
  Family    physics - GDN, prior-only - GDN, physics - prior-only; analysis.paired_groups
            grouped by gyro segment, 10,000 draws, seed 0; all 60, plus the <= 0.9 scene row
            (descriptive, small n). The informative contrast is physics - prior-only.
  Device    runs alone on MPS, after S0(a) finishes. The crash check (one non-dev train image)
            hit one intermittent "not positive definite or nonfinite" CG failure while a
            second MPS process ran; a rerun passed.
  Failures  the same policy as S0(a) (shared code): diagnostics recorded, one retry on the
            same device, kept with "retried": true or recorded as failed; failed cases are
            excluded and counted. Replay: 3 IDs by random.Random(1), max |output difference|
            and PSNR differences.
  Never     reads the S test split; no tuning or selection on these numbers.

    uv run --frozen python examples/s0b_physics_refine.py --gdn CKPT --drunet CKPT \\
        --cache "/Volumes/PortableSSD/Zohar Research/benchmarks/runs/s0b-gdn"
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s0a_matched_gap import ROOT, guarded, region_psnr, replay, traced_denoiser  # noqa: E402

from gyrorestore import gyrodeblur, rsblur  # noqa: E402
from gyrorestore.analysis import paired_groups  # noqa: E402
from gyrorestore.benchmark import K, gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp, schedule  # noqa: E402

STAGES, GDN_RMSE = 4, 11 / 255
ARMS = ("gdn", "physics", "prior")
REGIONS = ("support", "border", "light")
CONTRASTS = (("physics", "gdn"), ("prior", "gdn"), ("physics", "prior"))


def run_case(case, starts, stream, models, device, cache, ctx):
    gdn, dru, mats = models

    def read(d):
        path = ROOT / f"train/{d}/{case:06d}.png"
        return np.array(Image.open(path).convert("RGB"), np.float32) / 255

    clean, sat = read("avg_blur"), read("sat_mask")
    reference = np.array(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"))
    shape, s = clean.shape[:2], starts[case - 1]
    t_ns, rates = stream[0][s : s + 11], stream[1][s : s + 11]
    draw = rsblur.sample(np.random.default_rng(case))
    observed = rsblur.synthesize(
        torch.from_numpy(clean), torch.from_numpy(sat), draw, mats,
        torch.Generator().manual_seed(case),
    )  # fmt: skip
    y = observed.permute(2, 0, 1).float().contiguous().to(device)
    cached = cache / f"{case:06d}.npy"
    if not cached.exists():
        field = torch.from_numpy(generate(t_ns, rates, K, shape).vectors).permute(2, 0, 1)
        out = gyrodeblur.predict(gdn, y, field.float().contiguous().to(device))
        np.save(cached, out.cpu().numpy())
    x0 = torch.from_numpy(np.load(cached)).to(device)
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g, k = torch.tensor(rates, dtype=torch.float64), torch.tensor(K, dtype=torch.float64)
    n = pose_count(t, g, k, 0.0, float(t[-1]), shape)
    h, w = exposure_homographies(t, g, k, 0.0, float(t[-1]), samples=n)
    op = MotionBlur(h.float().to(device), w.float().to(device), shape)
    valid = op.mask.cpu().numpy()
    light = sat.max(-1) > 0
    support = valid & ~light
    masks = {"support": support, "border": ~valid, "light": light & valid}
    sigma_y = blind_sigma(observed.numpy(), support)
    sigma_start = max(GDN_RMSE, sigma_y)
    mask3 = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
    ctx["condition"] = "noisy"
    physics = restore_pnp(
        y, op.forward, op.adjoint, traced_denoiser(ctx, dru, op, y, mask3, x0),
        noise_sigma=sigma_y, stages=STAGES, mask=mask3, initial=x0, start_sigma=sigma_start,
    )  # fmt: skip
    prior = x0
    for level in schedule(sigma_y, STAGES, sigma_start)[1]:
        prior = denoise(dru, prior, float(level))
    outputs = {
        "gdn": x0,
        "physics": torch.where(mask3, physics.image, x0),
        "prior": torch.where(mask3, prior, x0),
    }
    row = {
        "id": case,
        "x0_sha256": hashlib.sha256(cached.read_bytes()).hexdigest(),
        "sigma_y": sigma_y,
        "sigma_start": sigma_start,
        "nonconverged": sum(not r.converged for r in physics.solves),
        "share": {r: float(m.mean()) for r, m in masks.items()},
    }
    for arm, out in outputs.items():
        full = gyroblur_metrics(out.cpu(), reference)
        row[f"{arm}_psnr"], row[f"{arm}_ssim"] = full["psnr_db"], full["ssim"]
        for region in REGIONS:
            row[f"{arm}_{region}"] = region_psnr(out, reference, masks[region])
    return row, {arm: out.cpu() for arm, out in outputs.items()}


def summarise(rows, segment_of, ids):
    summary = {}
    for ours, baseline in CONTRASTS:
        for metric in ("psnr", "ssim", *REGIONS):
            pairs = [
                {"id": r["id"], "group": segment_of[str(r["id"])], "seed": 0,
                 "ours": r[f"{ours}_{metric}"], "baseline": r[f"{baseline}_{metric}"]}
                for r in rows
                if r["id"] in ids and "failure" not in r
                and r[f"{ours}_{metric}"] is not None
                and r[f"{baseline}_{metric}"] is not None
            ]  # fmt: skip
            key = f"{ours}-{baseline}_{metric}"
            summary[key] = paired_groups(pairs) if len({p["group"] for p in pairs}) > 1 else None
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gdn", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("reports/s0b-physics-refine.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    args.cache.mkdir(parents=True, exist_ok=True)
    subsample = json.loads(Path("reports/s0a-subsample.json").read_text())
    root_starts = ROOT / "train/GyroBlur-Synth_train_starting_point.txt"
    starts = [int(x) for x in root_starts.read_text().split()]
    lines = [line.split() for line in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream = (
        np.array([int(r[0]) for r in lines], np.int64),
        np.array([[float(v) for v in r[1:]] for r in lines]),
    )
    models = (
        gyrodeblur.load_network(args.gdn, device=args.device),
        load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                    device=device),
        rsblur.matrices(),
    )  # fmt: skip
    partial = args.out.with_suffix(".partial.jsonl")
    rows = []
    if partial.exists():
        rows = [json.loads(line) for line in partial.read_text().splitlines()]
    done = {r["id"] for r in rows}
    replay_ids = sorted(random.Random(1).sample(subsample["ids"], 3))
    kept = {}

    def run_for(case):
        return lambda ctx: run_case(case, starts, stream, models, device, args.cache, ctx)

    for case in subsample["ids"]:
        if case in done:
            continue
        row, outputs = guarded(run_for(case), case, device)
        if case in replay_ids and outputs is not None:
            kept[case] = outputs
        rows.append(row)
        with partial.open("a") as handle:
            handle.write(json.dumps(row) + "\n")  # survives an interrupted run
        print(case, "done", flush=True)
    report = {
        "cases": len(rows),
        "label": "non-confirmatory development; GyroDeblurNet saw every dev image",
        "devices": {arm: args.device for arm in ARMS},
        "difference": "first arm minus second (e.g. physics - gdn)",
        "all": summarise(rows, subsample["segment_of"], set(subsample["ids"])),
        "scene_row_descriptive_small_n": summarise(
            rows, subsample["segment_of"], set(subsample["scene_subset_ids"])
        ),
        "nonconverged_total": int(sum(r.get("nonconverged", 0) for r in rows)),
        "failed_cases": [r["id"] for r in rows if "failure" in r],
        "retried_cases": [r["id"] for r in rows if r.get("retried")],
        "replay": replay(run_for, rows, kept, replay_ids, device),
        "mps_exclusive": "nothing else used MPS during this run (operator statement)",
        "crash_check_note": "one intermittent CG failure on non-dev train image 1 before "
        "the rule commit, while a second MPS process ran; reruns passed",
        "per_case": rows,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
