#!/usr/bin/env python3
"""019 §24 T1 on V1 calibration frames 9–20 (rule d1b7703): single H vs robust LS over an H
ensemble.

Arms at centre t_d = A2's +5 ms: "single" (one H), "t1" (J = 5 operators at centre + {−8, −4, 0, 4,
8} ms, uniform weights), "t3" (single H, final σ floor ×2; reported only), "t4" (σ ×1.4,
matched-smoothing control). Method path otherwise
unchanged (pretrained DRUNet, DPIR, gB, floor3, valid ∩ ¬light_y). Records PSNR, gradient energy,
ripple, seconds. No training; V1 test/val untouched.

    python examples/v1_t1.py --root V1CAL_DIR --out ROWS.jsonl [--first 8 --count 12] [--arms ...]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from r_t1 import S2, s2_terms  # noqa: E402
from s_fair_eval import light_y  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.artefacts import luminance, ripple_ratio  # noqa: E402
from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, ensemble_operator, restore_pnp  # noqa: E402

CENTRE_MS = 5.0
OFFSETS_MS = (-8, -4, 0, 4, 8)
SIGMA_SCALE = {"t3": 2.0, "t4": 1.4}  # t4: matched-smoothing control (9fe6f93)


def operator_at(frame, t_ms):
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = t_ms / 1000
    frame.poses = gate_g.pose_count(
        frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
        camera_from_imu=frame.align, nuisance=nuisance,
    )  # fmt: skip
    return frame.operator(nuisance, None)


def grad_energy(image):
    lum = luminance(image)
    return float(lum.diff(dim=0).square().sum() + lum.diff(dim=1).square().sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", type=int, default=8)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--arms", nargs="*", default=["single", "t1", "t3"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    picks = picks[args.first : args.first + args.count]
    done = set()
    if args.out.exists():
        done = {(r["video"], r["index"], r["arm"]) for r in map(json.loads, args.out.open())}
    for pick in picks:
        folder = args.root / "GyroVD_Syn_train" / pick["video"]
        frame = gate_g.Frame(folder, pick["index"], device)
        reference = gate_g.stored_reference(folder, pick["index"])
        light = light_y(frame.y.permute(1, 2, 0).cpu())
        for arm in args.arms:
            if (pick["video"], pick["index"], arm) in done:
                continue
            tick = time.perf_counter()
            times = [CENTRE_MS + o for o in OFFSETS_MS] if arm == "t1" else [CENTRE_MS]
            ops = [operator_at(frame, t) for t in times]
            valid = ops[0].mask.cpu().numpy()
            for op in ops[1:]:
                valid = valid & op.mask.cpu().numpy()
            support = valid & ~light
            sigma = max(blind_sigma(frame.y_np, support), FLOOR) * SIGMA_SCALE.get(arm, 1)
            forward, adjoint = ensemble_operator([o.forward for o in ops], [o.adjoint for o in ops])
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            wrap = {"passthrough": "high"} if arm in S2 else {}
            terms = s2_terms(arm, frame.y, ops[0]) if arm in S2 else {}
            with torch.no_grad():
                x = restore_pnp(frame.y, forward, adjoint,
                                lambda z, s, w=wrap: gamma_denoise(dru, z, s, sigma_map=False, **w),
                                noise_sigma=sigma, mask=mask, **terms).image  # fmt: skip
            row = {"video": pick["video"], "index": pick["index"], "arm": arm}
            row["psnr_db"] = gyrodvd_metrics(gate_g.srgb_bytes(x), reference)["psnr_db"]
            row["grad_energy"] = grad_energy(x.cpu())
            row["ripple"] = ripple_ratio(x.cpu(), frame.y.cpu())
            row["seconds"] = time.perf_counter() - tick
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print("ROW", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
