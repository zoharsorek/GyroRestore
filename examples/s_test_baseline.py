#!/usr/bin/env python3
"""Our current pipeline on GyroBlur-Synth's 640 test images, in GyroDeblurNet's setting.

PROTOCOL: 002 Amendment 3 (S test access 3, the user's decision of 10 October 2026),
committed before any test output of our pipeline exists.

  Inputs    the released test blurry image (test/avg_blur, noise baked in) and sat_mask;
            the raw gyro samples s..s+10 of gyro_test.txt, s = line ID of the test
            starting-point file (the convention used for train). No released motion field.
  H         geometry.exposure_homographies over the 11 samples with ideal calibration (A2),
            pose count geometry.pose_count on the full frame; MotionBlur (valid mask).
  Restore   colour DRUNet DPIR (D2): pnp.restore_pnp, 8 stages, CG cap 300, rtol 1e-5,
            data-term support = H's valid mask minus sat_mask > 0, sigma = pnp.blind_sigma
            over that support (D1). The output is used on the full frame.
  Score     benchmark.score_predictions: the paper's convention (clip, x255, truncate to
            uint8, RGB PSNR, 7-pixel SSIM, mean over all 640); a failed case scores the
            input (input fallback) and is counted, as in the B6 reproduction.
  Compare   the mean against the paper's 27.28 dB / 0.7803 and our B6 reproduction
            (reports/protocol008-full640-scores.jsonl), with the per-image paired
            difference. Descriptive: S test's bootstrap groups are not built yet.
  Shards    position in the sorted ID list mod --shards; one GPU type (L4) for all shards.
  Never     tunes, selects or retries on these numbers; nothing here changes the method.

    uv run --frozen python examples/s_test_baseline.py --drunet CKPT --device cuda \\
        --shard 0 --shards 4 --out-dir DIR --cache-entries 400000000
    uv run --frozen python examples/s_test_baseline.py --summarise DIR
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import operator as operator_module
from gyrorestore.benchmark import K, score_predictions
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.geometry import exposure_homographies, pose_count
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp

ROOT = Path("data/GyroBlur-Synth")
PAPER = {"psnr_db": 27.28, "ssim": 0.7803}


def restore(case, starts, stream, dru, device):
    def read(kind):
        return np.array(Image.open(ROOT / f"test/{kind}/{case}.png").convert("RGB"))

    blurry, sat = read("avg_blur"), read("sat_mask")
    shape, s = blurry.shape[:2], starts[int(case) - 1]
    t_ns, rates = stream[0][s : s + 11], stream[1][s : s + 11]
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g, k = torch.tensor(rates, dtype=torch.float64), torch.tensor(K, dtype=torch.float64)
    n = pose_count(t, g, k, 0.0, float(t[-1]), shape)
    h, w = exposure_homographies(t, g, k, 0.0, float(t[-1]), samples=n)
    op = MotionBlur(h.float().to(device), w.float().to(device), shape)
    support = op.mask.cpu().numpy() & ~(sat.max(-1) > 0)
    observed = blurry.astype(np.float32) / 255
    sigma = blind_sigma(observed, support)
    y = torch.from_numpy(observed).permute(2, 0, 1).contiguous().to(device)
    mask3 = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
    result = restore_pnp(
        y, op.forward, op.adjoint, lambda x, level: denoise(dru, x, level),
        noise_sigma=sigma, mask=mask3,
    )  # fmt: skip
    info = {"poses": n, "sigma": sigma, "support": float(support.mean()),
            "nonconverged": sum(not r.converged for r in result.solves)}  # fmt: skip
    return torch.from_numpy(observed).permute(2, 0, 1), result.image.cpu(), read("sharp"), info


def run(args):
    if args.cache_entries is not None:
        operator_module.CACHE_ENTRIES = args.cache_entries
    device = torch.device(args.device)
    ids = sorted(
        p.stem for p in listing((ROOT / "test/avg_blur").glob("*.png")) if p.stem.isdigit()
    )
    assert len(ids) == 640, len(ids)
    mine = ids[args.shard :: args.shards]
    starts = [
        int(x) for x in (ROOT / "test/GyroBlur-Synth_test_starting_point.txt").read_text().split()
    ]
    lines = [line.split() for line in (ROOT / "gyro_test.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / f"shard{args.shard}.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(line)["id"] for line in rows_path.read_text().splitlines()}
    for case in mine:
        if case in done:
            continue
        began = time.perf_counter()
        error, info, prediction = None, {}, None
        try:
            observed, prediction, sharp, info = restore(case, starts, stream, dru, device)
        except (ValueError, RuntimeError) as failure:  # input fallback, as for B6
            error = str(failure)
            observed = torch.from_numpy(
                np.array(Image.open(ROOT / f"test/avg_blur/{case}.png").convert("RGB"), np.float32)
                / 255
            ).permute(2, 0, 1)
            sharp = np.array(Image.open(ROOT / f"test/sharp/{case}.png").convert("RGB"))
        scored = score_predictions(
            {case: observed}, {case: sharp}, {} if prediction is None else {case: prediction}
        )[0]
        row = scored | {"error": error, "seconds": time.perf_counter() - began} | info
        if prediction is not None:
            data = (prediction.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
            row["prediction_sha256"] = hashlib.sha256(data.tobytes()).hexdigest()
            Image.fromarray(data).save(args.out_dir / f"{case}.png")
        with rows_path.open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(case, f"{row['metrics']['psnr_db']:.2f} dB", f"{row['seconds']:.0f} s", flush=True)


def summarise(folder):
    rows = [
        json.loads(line)
        for p in sorted(listing(folder.glob("shard*.jsonl")))
        for line in p.read_text().splitlines()
    ]
    b6_rows = Path("reports/protocol008-full640-scores.jsonl").read_text().splitlines()
    b6 = {r["id"]: r["metrics"] for r in map(json.loads, b6_rows)}
    ids = sorted(r["id"] for r in rows)
    assert ids == sorted(b6) and len(ids) == 640, "need all 640 test IDs"
    ours = {r["id"]: r["metrics"] for r in rows}
    summary = {"cases": 640, "failures": sum(r["failure"] is not None for r in rows),
               "nonconverged_solves": sum(r.get("nonconverged", 0) for r in rows),
               "paper_gyrodeblurnet": PAPER}  # fmt: skip
    for metric in ("psnr_db", "ssim"):
        diff = np.array([ours[i][metric] - b6[i][metric] for i in ids])
        summary[metric] = {
            "ours": float(np.mean([ours[i][metric] for i in ids])),
            "gyrodeblurnet_reproduced": float(np.mean([b6[i][metric] for i in ids])),
            "mean_difference": float(diff.mean()),
            "share_ours_better": float((diff > 0).mean()),
        }
    print(json.dumps(summary, indent=1))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarise", type=Path)
    parser.add_argument("--drunet")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--cache-entries", type=int, default=None)
    args = parser.parse_args()
    summarise(args.summarise) if args.summarise else run(args)


if __name__ == "__main__":
    main()
