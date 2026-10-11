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
  Failures  (rule change of 10 October, before any case completed; the first launch was
            stopped at 0 cases.) A ValueError in a case is recorded with its condition,
            stage, device and diagnostics (finiteness of the current iterate, of H applied
            to it and of the data right-hand side). The case is retried ONCE on the same
            device: a pass is kept with "retried": true and the first error; a second
            failure is recorded as a failed case. No CPU fallback (D3). Failed cases are
            excluded from the analysis and counted in the report.
  Replay    after all cases, 3 IDs drawn with random.Random(1) are rerun; the report gives
            the max |difference| of every output and the PSNR differences.
  Device    runs alone on MPS; the report records that nothing else used MPS.
  Never     reads the S test split; no tuning or selection on these numbers.
  Device amendment (10 October 2026, before any case completed; no case output exists):
            the run moves from MPS to CUDA on Colab L4 GPUs (the user: "we must then first
            have the like-for-like comparison against GyroDeblurNet"; A100s are reserved
            for long runs the user prices). One GPU type for every case; the cases MAY be
            sharded across several L4s by a fixed rule, shard = position in the sorted ID
            list mod shard count, with the replay IDs unchanged (drawn over all 60).
            MotionBlur's stencil cache limit is raised to --cache-entries (commit 666a360;
            exact, a speed setting only). Before any case: examples/s0a_device_parity.py
            runs both arms on 3 non-dev TRAIN images on MPS and on an L4; G6 tolerance
            |dPSNR| <= 0.01 dB paired for every output, else stop and report. One case is
            timed there for the cost estimate, and the run waits for the user's go.
  Oracle-sigma amendment (10 October 2026, before any case completed; auditor, after the
            S test-640 baseline read -6.30 dB): in the noisy condition only, a THIRD arm
            "dpiroracle" runs the same DPIR with sigma = the std over the support of
            (noisy - noiseless) for the case's own draw (rsblur noise=False, same draw).
            Descriptive diagnostic separating "wrong sigma" from "wrong noise model":
            contrasts oracle - blind and every arm vs GDN. Device: one A100 (S's DPIR
            reference device since 002 Amendment 3), not L4; L4 parity stands for B6.
            Everything else above is unchanged.
  Floor3 amendment (11 October 2026, before any case ran; user: "go ahead with C on the
            A100"; auditor: fold a floor3 arm next to oracle-sigma): in BOTH conditions a
            fourth arm "dpirfloor3" runs the same DPIR with sigma = max(blind, 7.65/255), the
            V1 rule (002 A5). In "clean" the blind sigma is near zero, the V1 failure mode,
            so the clean-condition ceiling question ("is noise THE problem?") is read on
            dpirfloor3, not on the blind arm. Contrasts: floor3 - blind and floor3 - GDN per
            condition. Descriptive; nothing is selected here.

    uv run --frozen python examples/s0a_matched_gap.py --gdn CKPT --drunet CKPT
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import gyrodeblur, rsblur
from gyrorestore import operator as operator_module
from gyrorestore.analysis import paired_groups
from gyrorestore.benchmark import K, gyroblur_metrics
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp

ROOT = Path("data/GyroBlur-Synth")
CONDITIONS = ("noisy", "clean")
FLOOR = 7.65 / 255
REGIONS = ("support", "border", "light")


def region_psnr(prediction, reference, mask):
    """PSNR in the official byte domain over an H x W mask; None when the mask is empty."""
    if not mask.any():
        return None
    converted = (prediction.detach().cpu().clamp(0, 1) * 255).to(torch.uint8)
    error = converted.permute(1, 2, 0).numpy().astype(np.float64) - reference
    mse = float(np.mean(error[mask] ** 2))
    return None if mse == 0 else 10 * np.log10(255**2 / mse)


def traced_denoiser(ctx, dru, op, y, mask, initial):
    """Denoiser that records the stage and current iterate for failure diagnostics."""
    ctx.update(op=op, y=y, mask=mask, image=initial, stage=0)

    def apply(x, sigma):
        out = denoise(dru, x, sigma)
        ctx["stage"] += 1
        ctx["image"] = out
        return out

    return apply


def diagnose(ctx):
    found = {"condition": ctx.get("condition"), "stage": ctx.get("stage")}
    try:
        op, image = ctx["op"], ctx["image"]
        found["image_finite"] = bool(image.isfinite().all())
        found["h_image_finite"] = bool(op.forward(image).isfinite().all())
        found["rhs_finite"] = bool(op.adjoint(ctx["y"] * ctx["mask"]).isfinite().all())
    except (KeyError, ValueError, RuntimeError) as error:
        found["diagnostic_error"] = str(error)
    return found


def attempt(run, device):
    ctx = {}
    try:
        return run(ctx), None
    except ValueError as error:
        return None, {"error": str(error), "device": str(device), **diagnose(ctx)}


def guarded(run, case, device):
    """Run a case; on failure retry once on the same device; record both outcomes."""
    result, failure = attempt(run, device)
    if failure is None:
        return result
    result, second = attempt(run, device)
    if second is None:
        row, outputs = result
        return {**row, "retried": True, "first_failure": failure}, outputs
    return {"id": case, "failure": failure, "retry_failure": second}, None


def replay(run_for, rows, kept, ids, device):
    """Rerun the replay IDs; max |output difference| and PSNR differences per key."""
    report = []
    by_id = {r["id"]: r for r in rows}
    for case in ids:
        row, outputs = guarded(run_for(case), case, device)
        entry = {"id": case}
        if outputs is None or "failure" in by_id.get(case, {"failure": 1}):
            entry["failure"] = True
        else:
            if case in kept:
                entry["max_abs_output_difference"] = max(
                    float((outputs[k] - kept[case][k]).abs().max()) for k in outputs
                )
            entry["psnr_differences"] = {
                k: row[k] - by_id[case][k]
                for k in row
                if k.endswith(("_psnr", "_support", "_border", "_light"))
                and row[k] is not None and by_id[case].get(k) is not None
            }  # fmt: skip
        report.append(entry)
    return report


def run_case(case, starts, stream, models, device, ctx):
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
    row, outputs = {"id": case, "poses": n}, {}
    for condition in CONDITIONS:
        ctx["condition"] = condition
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
        mask3 = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
        out_dpir = restore_pnp(
            y, op.forward, op.adjoint, traced_denoiser(ctx, dru, op, y, mask3, y),
            noise_sigma=sigma, mask=mask3,
        )  # fmt: skip
        row[f"{condition}_sigma"] = sigma
        row[f"{condition}_dpir_nonconverged"] = sum(not r.converged for r in out_dpir.solves)
        arms = [("gdn", out_gdn), ("dpir", out_dpir.image)]
        out_floor = restore_pnp(  # Floor3 amendment: both conditions
            y, op.forward, op.adjoint, traced_denoiser(ctx, dru, op, y, mask3, y),
            noise_sigma=max(sigma, FLOOR), mask=mask3,
        )  # fmt: skip
        row[f"{condition}_dpirfloor3_nonconverged"] = sum(not r.converged for r in out_floor.solves)
        arms.append(("dpirfloor3", out_floor.image))
        if condition == "noisy":  # Amendment: descriptive oracle-sigma DPIR arm
            noiseless = rsblur.synthesize(
                torch.from_numpy(clean), torch.from_numpy(sat), draw, mats, noise=False
            )
            oracle = float((observed - noiseless).numpy()[support].std())
            out_oracle = restore_pnp(
                y, op.forward, op.adjoint, traced_denoiser(ctx, dru, op, y, mask3, y),
                noise_sigma=oracle, mask=mask3,
            )  # fmt: skip
            row["noisy_oracle_sigma"] = oracle
            row["noisy_dpiroracle_nonconverged"] = sum(not r.converged for r in out_oracle.solves)
            arms.append(("dpiroracle", out_oracle.image))
        for arm, out in arms:
            outputs[f"{condition}_{arm}"] = out.cpu()
            full = gyroblur_metrics(out.cpu(), reference)
            row[f"{condition}_{arm}_psnr"] = full["psnr_db"]
            row[f"{condition}_{arm}_ssim"] = full["ssim"]
            for region in REGIONS:
                row[f"{condition}_{arm}_{region}"] = region_psnr(out, reference, masks[region])
    return row, outputs


def summarise(rows, segment_of, ids):
    summary = {}
    for condition in CONDITIONS:
        for metric in ("psnr", "ssim", *REGIONS):
            pairs = [
                {"id": r["id"], "group": segment_of[str(r["id"])], "seed": 0,
                 "ours": r[f"{condition}_dpir_{metric}"],
                 "baseline": r[f"{condition}_gdn_{metric}"]}
                for r in rows if r["id"] in ids and "failure" not in r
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
    for metric in ("psnr", "ssim", *REGIONS):  # oracle sigma vs blind sigma, noisy only
        pairs = [
            {"id": r["id"], "group": segment_of[str(r["id"])], "seed": 0,
             "ours": r[f"noisy_dpiroracle_{metric}"], "baseline": r[f"noisy_dpir_{metric}"]}
            for r in rows if r["id"] in ids and "failure" not in r
            and r.get(f"noisy_dpiroracle_{metric}") is not None
            and r[f"noisy_dpir_{metric}"] is not None
        ]  # fmt: skip
        if len({p["group"] for p in pairs}) >= 2:
            summary[f"oracle_minus_blind_{metric}"] = paired_groups(pairs)
    for condition in CONDITIONS:  # Floor3 amendment
        for metric in ("psnr", "ssim", *REGIONS):
            for base in ("dpir", "gdn"):
                pairs = [
                    {"id": r["id"], "group": segment_of[str(r["id"])], "seed": 0,
                     "ours": r[f"{condition}_dpirfloor3_{metric}"],
                     "baseline": r[f"{condition}_{base}_{metric}"]}
                    for r in rows if r["id"] in ids and "failure" not in r
                    and r.get(f"{condition}_dpirfloor3_{metric}") is not None
                    and r[f"{condition}_{base}_{metric}"] is not None
                ]  # fmt: skip
                if len({p["group"] for p in pairs}) >= 2:
                    result = paired_groups(pairs)
                    result["mean_floor3"] = float(np.mean([p["ours"] for p in pairs]))
                    summary[f"{condition}_floor3_minus_{base}_{metric}"] = result
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gdn", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=Path("reports/s0a-matched-gap.json"))
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    if args.cache_entries is not None:
        operator_module.CACHE_ENTRIES = args.cache_entries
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
    replay_ids = sorted(random.Random(1).sample(subsample["ids"], 3))
    kept = {}

    def run_for(case):
        return lambda ctx: run_case(case, starts, stream, models, device, ctx)

    for case in subsample["ids"]:
        if case in done:
            continue
        row, outputs = guarded(run_for(case), case, device)
        if case in replay_ids and outputs is not None:
            kept[case] = outputs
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
            c: int(sum(r.get(f"{c}_dpir_nonconverged", 0) for r in rows)) for c in CONDITIONS
        },  # fmt: skip
        "failed_cases": [r["id"] for r in rows if "failure" in r],
        "retried_cases": [r["id"] for r in rows if r.get("retried")],
        "replay": replay(run_for, rows, kept, replay_ids, device),
        "device_exclusive": f"nothing else used {args.device} during this run (operator statement)",
        "per_case": rows,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
