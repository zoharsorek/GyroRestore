#!/usr/bin/env python3
"""S0(a): matched gap between GyroDeblurNet (B6) and colour DPIR with our H, decomposed.

Non-confirmatory development on the S dev split. GyroDeblurNet was trained on every S
training image, dev included, so this gap is an UPPER bound on its advantage
(002 Amendment 2 part 1, B3).

PROTOCOL, fixed before the first run:

  Cases     the 60 IDs of reports/s0a-subsample.json (2 per dev gyro segment).
  Inputs    per case one seeded RSBlur draw (numpy and torch seeds = the case number),
            identical for both arms. Conditions: "noisy" (train.py steps 1-8, primary) and
            "clean" (the same draw with noise=False: saturation and colour pipeline only),
            the latter to attribute the gap to noise.
  B6        official checkpoint (hash-checked) on MPS; the released generator on the raw
            gyro (samples s..s+10), the same field passed twice (test.py convention).
  DPIR      colour DRUNet (002 A2 part 3, D2), 8 stages, CG cap 300, rtol 1e-5, on MPS.
            H = exposure_homographies over s..s+10, pose_count, ideal calibration (A2).
            Data-term support = H's valid mask minus sat_mask > 0 (A2).
            sigma = pnp.blind_sigma on the input over that support (D1).
  Metric    the official byte domain (clamp to [0, 1], x255, uint8 truncation; RGB).
            Headline: benchmark.gyroblur_metrics full-frame PSNR/SSIM. Decomposition:
            PSNR over (a) the data-term support, (b) the border = outside H's valid mask,
            (c) light sources = sat_mask > 0. A region with no pixels is null.
  Analysis  difference DPIR - B6 per case; analysis.paired_groups with group = gyro
            segment, 10,000 draws, seed 0. Reported for every metric x condition, for all
            60 cases and for the <= 0.9 scene row ("descriptive, small n").
            Non-converged CG solves are counted and kept.
  Never     reads the S test split; no tuning or selection on these numbers.

    uv run --frozen python examples/s0a_matched_gap.py --gdn CKPT --drunet CKPT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import gyrodeblur, rsblur
from gyrorestore.analysis import paired_groups
from gyrorestore.benchmark import K, gyroblur_metrics
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp

ROOT = Path("data/GyroBlur-Synth")
CONDITIONS = ("noisy", "clean")
REGIONS = ("support", "border", "light")


def region_psnr(prediction, reference, mask):
    """PSNR in the official byte domain over an H x W mask; None when the mask is empty."""
    if not mask.any():
        return None
    converted = (prediction.detach().cpu().clamp(0, 1) * 255).to(torch.uint8)
    error = converted.permute(1, 2, 0).numpy().astype(np.float64) - reference
    mse = float(np.mean(error[mask] ** 2))
    return None if mse == 0 else 10 * np.log10(255**2 / mse)


def run_case(case, starts, stream, models, device):
    gdn, dru, mats = models

    def read(d):
        return (
            np.array(Image.open(ROOT / f"train/{d}/{case:06d}.png").convert("RGB"), np.float32)
            / 255
        )

    clean, sat = read("avg_blur"), read("sat_mask")
    reference = np.array(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"))
    shape, s = clean.shape[:2], starts[case - 1]
    t_ns, rates = stream[0][s : s + 11], stream[1][s : s + 11]
    field = torch.from_numpy(generate(t_ns, rates, K, shape).vectors).permute(2, 0, 1)
    field = field.float().contiguous().to(device)
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g, k = torch.tensor(rates, dtype=torch.float64), torch.tensor(K, dtype=torch.float64)
    n = pose_count(t, g, k, 0.0, float(t[-1]), shape)
    h, w = exposure_homographies(t, g, k, 0.0, float(t[-1]), samples=n)
    op = MotionBlur(h.float().to(device), w.float().to(device), shape)
    valid = op.mask.cpu().numpy()
    light = sat.max(-1) > 0
    support = valid & ~light
    masks = {"support": support, "border": ~valid, "light": light}
    row = {"id": case, "poses": n}
    for condition in CONDITIONS:
        draw = rsblur.sample(np.random.default_rng(case))
        observed = rsblur.synthesize(
            torch.from_numpy(clean),
            torch.from_numpy(sat),
            draw,
            mats,
            torch.Generator().manual_seed(case),
            noise=condition == "noisy",
        )
        sigma = blind_sigma(observed.numpy(), support)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        out_gdn = gyrodeblur.predict(gdn, y, field)
        out_dpir = restore_pnp(
            y, op.forward, op.adjoint, lambda x, sg: denoise(dru, x, sg),
            noise_sigma=sigma,
            mask=torch.from_numpy(support).to(device)[None].expand(3, -1, -1),
        )  # fmt: skip
        row[f"{condition}_sigma"] = sigma
        row[f"{condition}_dpir_nonconverged"] = sum(not r.converged for r in out_dpir.solves)
        for arm, out in (("gdn", out_gdn), ("dpir", out_dpir.image)):
            full = gyroblur_metrics(out.cpu(), reference)
            row[f"{condition}_{arm}_psnr"] = full["psnr_db"]
            row[f"{condition}_{arm}_ssim"] = full["ssim"]
            for region in REGIONS:
                row[f"{condition}_{arm}_{region}"] = region_psnr(out, reference, masks[region])
    return row


def summarise(rows, segment_of, ids):
    summary = {}
    for condition in CONDITIONS:
        for metric in ("psnr", "ssim", *REGIONS):
            pairs = [
                {"id": r["id"], "group": segment_of[str(r["id"])], "seed": 0,
                 "ours": r[f"{condition}_dpir_{metric}"],
                 "baseline": r[f"{condition}_gdn_{metric}"]}
                for r in rows if r["id"] in ids
                and r[f"{condition}_dpir_{metric}"] is not None
                and r[f"{condition}_gdn_{metric}"] is not None
            ]  # fmt: skip
            key = f"{condition}_{metric}"
            if len({p["group"] for p in pairs}) < 2:
                summary[key] = None
                continue
            result = paired_groups(pairs)
            result["mean_dpir"] = float(np.mean([p["ours"] for p in pairs]))
            result["mean_gdn"] = float(np.mean([p["baseline"] for p in pairs]))
            summary[key] = result
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gdn", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("reports/s0a-matched-gap.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    subsample = json.loads(Path("reports/s0a-subsample.json").read_text())
    scene = set(subsample["scene_subset_ids"])
    starts = [int(x) for x in (ROOT / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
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
    for case in subsample["ids"]:
        if case in done:
            continue
        row = run_case(case, starts, stream, models, device)
        rows.append(row)
        with partial.open("a") as stream_out:
            stream_out.write(json.dumps(row) + "\n")  # survives an interrupted run
        print(case, "done", flush=True)
    report = {
        "cases": len(rows),
        "label": "non-confirmatory development; GyroDeblurNet saw every dev image",
        "devices": {"gdn": args.device, "dpir": args.device},
        "difference": "DPIR - GyroDeblurNet (negative = GyroDeblurNet ahead)",
        "all": summarise(rows, subsample["segment_of"], set(subsample["ids"])),
        "scene_row_descriptive_small_n": summarise(rows, subsample["segment_of"], scene),
        "nonconverged_total": {
            c: int(sum(r[f"{c}_dpir_nonconverged"] for r in rows)) for c in CONDITIONS
        },  # fmt: skip
        "per_case": rows,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
