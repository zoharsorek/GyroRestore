#!/usr/bin/env python3
"""Why does DPIR + our H land BELOW the blurry input on V1? The data-term sigma, tested.

PROTOCOL (committed before any restoration; auditor's design after the V1 calibration fit
showed H is not the cause: placeholder axes confirmed, floor ratio 0.095 with t_d = +5 ms):

  Frames    the 20 calibration frames of reports/v1-a2-calibration.json (43 reserved V1
            train videos; development data; t_d was fitted on them, so H is in-sample).
  H         A2 with the frozen V1 calibration: camera_from_imu diag(1, -1, -1), t_d = +5 ms;
            pose_count with that calibration; valid-mask support.
  Arms      DPIR (colour DRUNet, 8 stages, CG cap 300, rtol 1e-5), differing ONLY in the
            data-term sigma:
              blind    pnp.blind_sigma over the support (as in the V1 like-for-like);
              oracle   rms over the support of (H x_gt - y): sensor noise + model error,
                       needs x_gt, explains but is not deployable (descriptive);
              floor1   max(blind, 2.55/255)   fixed a priori from DPIR's own deblurring
              floor3   max(blind, 7.65/255)   noise levels; both reported, none selected.
  Score     V1 convention: gyrodvd_metrics on sRGB bytes (round(clip ** (1/2.2) x 255)),
            against B0 (the blurry input) on the same frames; non-converged CG counts;
            sRGB panels of the first 3 frames for every arm.
  Never     reads the 100 V1 like-for-like frames, V1 val/test or 016 frames; nothing is
            selected here for the scoreboard.

    python examples/v1_sigma_diagnostic.py --root SUBSET_DIR --drunet CKPT --out-dir OUT \\
        --cache-entries 1500000000 [--frames 2] [--arms blind floor3]

Amendment (10 October 2026, before any restoration; user: "2 x L4 in parallel"): --arms runs
a subset of the arms so two same-type L4s split the work (blind + floor3 | oracle + floor1).
Every arm's sigma, frames and code are unchanged; rows of the two halves are merged by
(video, index) for the summary.

Amendment 2 (10 October 2026, before any IRLS restoration; user: "go with C then A"; the
residual map a9f64f9 found the residual LOCALISED on edges): arm irls3 = floor3's sigma
plus pnp.restore_pnp's IRLS data weights, robust_scale c = 3 x the floor3 sigma (fixed a
priori, auditor's value), weights from the second stage on. Run alone (--arms irls3) on
one L4; contrasted per frame against the committed floor3 rows (9f81b6d, L4).
  Reading   IRLS HELPS iff mean PSNR(irls3 - floor3) >= +0.30 dB and irls3 is better on
            >= 14 of 20 frames; NO GAIN iff the mean is within +-0.10 dB; HURTS iff
            <= -0.30 dB; otherwise INCONCLUSIVE. Also reported vs B0, SSIM, panels.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402

from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

T_D = 0.005
FLOORS = {"floor1": 2.55 / 255, "floor3": 7.65 / 255}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--frames", type=int, default=20, help="timing smoke: first N frames")
    parser.add_argument("--arms", nargs="+", default=["blind", "oracle", *FLOORS])
    args = parser.parse_args()
    gate_g.CACHE = args.cache_entries
    device = torch.device(args.device)
    dru = load_drunet(
        args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
    )
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][: args.frames]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = T_D
    rows = []
    for n, pick in enumerate(picks):
        began = time.perf_counter()
        folder = args.root / "GyroVD_Syn_train" / pick["video"]
        frame = gate_g.Frame(folder, pick["index"], device)  # placeholder axes = calibrated axes
        frame.poses = gate_g.pose_count(
            frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
            camera_from_imu=frame.align, nuisance=nuisance,
        )  # fmt: skip
        op = frame.operator(nuisance, None)
        support = op.mask.cpu().numpy()
        mask3 = op.mask[None].expand(3, -1, -1)
        reference = gate_g.stored_reference(folder, pick["index"])
        residual = (op.forward(frame.x) - frame.y)[mask3]
        blind = blind_sigma(frame.y_np, support)
        sigmas = {"blind": blind, "oracle": float(residual.square().mean().sqrt())}
        sigmas |= {k: max(blind, v) for k, v in FLOORS.items()}
        sigmas["irls3"] = sigmas["floor3"]
        row = {
            "video": pick["video"],
            "index": pick["index"],
            "poses": frame.poses,
            "sigma": sigmas,
        }
        row["b0"] = gyrodvd_metrics(gate_g.srgb_bytes(frame.y), reference)
        for arm in args.arms:
            sigma = sigmas[arm]
            result = restore_pnp(frame.y, op.forward, op.adjoint, lambda x, s: denoise(dru, x, s),
                                 noise_sigma=sigma, mask=mask3,
                                 robust_scale=3 * sigma if arm == "irls3" else None)  # fmt: skip
            encoded = gate_g.srgb_bytes(result.image)
            row[arm] = gyrodvd_metrics(encoded, reference)
            row[arm]["nonconverged"] = sum(not r.converged for r in result.solves)
            if n < 3:
                Image.fromarray(encoded).save(args.out_dir / f"{n}_{arm}.png")
        if n < 3:
            Image.fromarray(gate_g.srgb_bytes(frame.y)).save(args.out_dir / f"{n}_b0.png")
        row["seconds"] = time.perf_counter() - began
        rows.append(row)
        with (args.out_dir / "rows.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(n, f"{row['seconds']:.0f} s", flush=True)
    arms = args.arms
    summary = {
        arm: {
            "psnr_minus_b0": float(np.mean([r[arm]["psnr_db"] - r["b0"]["psnr_db"] for r in rows])),
            "ssim_minus_b0": float(np.mean([r[arm]["ssim"] - r["b0"]["ssim"] for r in rows])),
            "frames_better_than_b0": sum(r[arm]["psnr_db"] > r["b0"]["psnr_db"] for r in rows),
            "nonconverged": sum(r[arm]["nonconverged"] for r in rows),
            "median_sigma": float(np.median([r["sigma"][arm] for r in rows])),
        }
        for arm in arms
    }
    summary["frames"] = len(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
