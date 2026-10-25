#!/usr/bin/env python3
"""019 §28 diagnostic: what each of the 8 DPIR stages (CG solve → DRUNet) does on R20 (descriptive).

Runs the "single" arm exactly as r_t1 (own H, light_y support, gB) with gamma_wrap.gamma_denoise
wrapped to record each stage's solve z_k (denoiser input) and denoised x_k. Checks the final x_8
against the stored single output (byte parity). Per stage, on the support: data residual rms
|H x − y|, fractions < 0 and > 1, gradient energy, ripple ratio, blob fraction (r_t1 / s24_diag
definitions). Saves B6-encoded PNGs of every z_k and x_k.

    python examples/r28_stages.py --scenes 002 027 --out DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gamma_wrap  # noqa: E402
from r_eval import SHAPE  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from r_t1 import grad_energy  # noqa: E402
from s24_diag import BLACK, BLOB_Y  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.artefacts import ripple_ratio  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402

PREP = Path("data/GyroBlur-Real-prep")
RUNS = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s24-r20")


def stats(x, y, op, support):
    m = torch.from_numpy(support).to(x.device)
    r = (op.forward(x) - y).square().mean(0)[m].mean().sqrt()
    lum_x, lum_y = x.mean(0), y.mean(0)
    return {
        "residual_rms": float(r),
        "below0": float((x < 0).float().mean()),
        "above1": float((x > 1).float().mean()),
        "grad_energy": grad_energy(x.cpu()),
        "ripple": ripple_ratio(x.cpu(), y.cpu()),
        "blob_frac": float(((lum_x.clamp(0, 1) < BLACK) & (lum_y > BLOB_Y)).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    args.out.mkdir(parents=True, exist_ok=True)
    original = gamma_wrap.gamma_denoise
    report = {}
    for scene in args.scenes:
        meta, y = load(PREP, scene, device)
        op = own_operator(meta, AXES, SHAPE, device)[0]
        support = support_of(op, y, "light_y")
        trace = []

        def recording(model, z, s, trace=trace, **kw):
            x = original(model, z, s, **kw)
            trace.append((z.clone(), x.clone(), s))
            return x

        gamma_wrap.gamma_denoise = recording
        try:
            x, _ = gamma_wrap.dpir(y, op, support, dru, False)
        finally:
            gamma_wrap.gamma_denoise = original
        stored = np.asarray(Image.open(RUNS / f"{scene}_single.png").convert("RGB"))
        rows = [{"stage": 0, "kind": "y"} | stats(y, y, op, support)]
        Image.fromarray(encode(y)).save(args.out / f"{scene}_y.png")
        for k, (z, xk, s) in enumerate(trace, 1):
            Image.fromarray(encode(z)).save(args.out / f"{scene}_z{k}.png")
            Image.fromarray(encode(xk)).save(args.out / f"{scene}_x{k}.png")
            rows.append(
                {"stage": k, "kind": "solve", "sigma255": s * 255} | stats(z, y, op, support)
            )
            rows.append(
                {"stage": k, "kind": "denoised", "sigma255": s * 255} | stats(xk, y, op, support)
            )
        report[scene] = {
            "parity_bytes_equal": bool(np.array_equal(encode(x), stored)),
            "rows": rows,
        }
        print(scene, "parity", report[scene]["parity_bytes_equal"], flush=True)
    (args.out / "stages.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
