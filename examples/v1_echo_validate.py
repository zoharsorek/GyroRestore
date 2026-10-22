#!/usr/bin/env python3
"""019 §23 echo validation on the 20 V1 calibration frames (rule ff09567, statistics 90b98c0).

Per frame and per t_d on the grid (−20…+20 ms in 2 ms steps, plus A2's +5 ms): A2 H with that t_d,
the method path (pretrained DRUNet, DPIR CG cap 300, gB, floor3 σ, valid ∩ ¬light_y support), then
PSNR vs the reference (V1 convention), echo_ratio and its gradient energy, ripple_ratio. No
training; V1 test/val untouched.

    python examples/v1_echo_validate.py --root V1CAL_DIR --out ROWS.jsonl [--frames 2] [--grid 0 5]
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
from s_fair_eval import light_y  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.artefacts import echo_ratio, ripple_ratio  # noqa: E402
from gyrorestore.benchmark import gyrodvd_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

GRID_MS = sorted({*range(-20, 21, 2), 5})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--grid", type=float, nargs="*", help="probe only: subset of t_d (ms)")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][: args.frames]
    done = set()
    if args.out.exists():
        done = {(r["video"], r["index"], r["t_d_ms"]) for r in map(json.loads, args.out.open())}
    for pick in picks:
        folder = args.root / "GyroVD_Syn_train" / pick["video"]
        frame = gate_g.Frame(folder, pick["index"], device)
        reference = gate_g.stored_reference(folder, pick["index"])
        light = light_y(frame.y.permute(1, 2, 0).cpu())
        for t_ms in args.grid or GRID_MS:
            if (pick["video"], pick["index"], t_ms) in done:
                continue
            tick = time.perf_counter()
            nuisance = torch.zeros(7, dtype=torch.float64)
            nuisance[0] = t_ms / 1000
            frame.poses = gate_g.pose_count(
                frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
                camera_from_imu=frame.align, nuisance=nuisance,
            )  # fmt: skip
            h, _ = frame.homographies(nuisance, None)
            op = frame.operator(nuisance, None)
            support = op.mask.cpu().numpy() & ~light
            sigma = max(blind_sigma(frame.y_np, support), FLOOR)
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            with torch.no_grad():
                x = restore_pnp(frame.y, op.forward, op.adjoint,
                                lambda z, s: gamma_denoise(dru, z, s, sigma_map=False),
                                noise_sigma=sigma, mask=mask).image  # fmt: skip
            row = {"video": pick["video"], "index": pick["index"], "t_d_ms": t_ms}
            row["psnr_db"] = gyrodvd_metrics(gate_g.srgb_bytes(x), reference)["psnr_db"]
            row |= echo_ratio(x.cpu(), h)
            row["ripple"] = ripple_ratio(x.cpu(), frame.y.cpu())
            row["seconds"] = time.perf_counter() - tick
            with args.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print("ROW", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
