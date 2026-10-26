#!/usr/bin/env python3
"""019 §27 adapter prior-preservation flag (C, auditor-approved 15f8105; not a gate).

The adapter with cond = 0 (r = 0, empty light_y) vs plain DRUNet on AWGN denoising of CBSD68
(out of distribution for S), σ 15 / 25 / 50: two-sided FLAG if any |Δ mean PSNR| > 0.05 dB.
KAIR / DPIR convention: noise added to the sRGB image without clipping (np seed per image),
output clipped and rounded to uint8 before PSNR. Plain DRUNet path: drunet.denoise.

    python examples/adapter_prior_check.py [--ckpt ADAPTER.pt] --record OUT.json [--limit N]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.adapter import AdaptedDRUNet  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402

CBSD68 = Path("/Volumes/PortableSSD/Zohar Research/datasets/CBSD68")
SIGMAS = (15, 25, 50)
TOL_DB = 0.05


def images(root):
    sums = dict(line.split()[::-1] for line in (root / "SHA256SUMS").read_text().splitlines())
    assert len(sums) == 68, len(sums)
    for name in sorted(sums):
        data = (root / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == sums[name], name
        yield name


def psnr(out, ref):
    q = (out.clamp(0, 1) * 255).round().permute(1, 2, 0).cpu().numpy().astype(np.float64)
    return float(10 * np.log10(255**2 / np.mean((q - ref.astype(np.float64)) ** 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    plain = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    adapter = AdaptedDRUNet(plain).to(device).eval()  # cond None → zeros
    if args.ckpt:
        missing = adapter.load_state_dict(torch.load(args.ckpt, map_location=device), strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
    names = list(images(CBSD68))[: args.limit]
    rows = {s: {"plain": [], "adapter": []} for s in SIGMAS}
    with torch.no_grad():
        for i, name in enumerate(names):
            ref = np.asarray(Image.open(CBSD68 / name).convert("RGB"))
            clean = torch.from_numpy(ref.astype(np.float32) / 255).permute(2, 0, 1)
            for s in SIGMAS:
                noise = np.random.default_rng(i).normal(0, s / 255, clean.shape).astype(np.float32)
                noisy = (clean + torch.from_numpy(noise)).to(device)
                rows[s]["plain"].append(psnr(denoise(plain, noisy, s / 255), ref))
                rows[s]["adapter"].append(psnr(denoise(adapter, noisy, s / 255), ref))
    rec = {"ckpt": str(args.ckpt), "images": len(names), "tol_db": TOL_DB, "sigma": {}}
    for s, r in rows.items():
        a, b = np.mean(r["plain"]), np.mean(r["adapter"])
        rec["sigma"][s] = {"plain_db": a, "adapter_db": b, "delta_db": b - a}
    rec["flag"] = any(abs(v["delta_db"]) > TOL_DB for v in rec["sigma"].values())
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(rec, indent=1) + "\n")
    print("PRIOR_CHECK", json.dumps(rec))


if __name__ == "__main__":
    main()
