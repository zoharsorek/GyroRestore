#!/usr/bin/env python3
"""Do our synthesised S dev inputs look like the released S test inputs? Input statistics only.

PROTOCOL: 002 Amendment 7 (input-only access to the S test inputs already read under
access 3; no outputs, no labels, no selection), committed before any statistic is computed.

  Dev       the 60 S0(a) cases: rsblur.synthesize of train avg_blur + sat_mask with the
            S0(a) draw (seed = case), float ("dev-float"), and the same rounded to 8 bits
            as a stored PNG would be ("dev-8bit").
  Test      the 640 released test/avg_blur PNGs (/255) and their sat_mask; no sharp image.
  Per image blind sigma (pnp.blind_sigma, full frame); clip fractions (any channel <= 0,
            >= 1); intensity mean, p1, p50, p99; saturated fraction (sat_mask > 0); in flat
            regions (5 x 5 box-smoothed gradient below its 30th percentile) the high-pass
            residual's inter-channel correlations (R-G, G-B) and its std in three
            brightness bins (< 0.15, 0.15-0.4, > 0.4), the signal-dependence profile.
  Reading   per statistic, the medians of the three groups side by side. Descriptive; it
            decides only whether 017's training synthesis needs aligning to the test inputs.

    uv run --frozen python examples/s_input_stats.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gyrorestore import rsblur  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.pnp import blind_sigma  # noqa: E402

ROOT = Path("data/GyroBlur-Synth")
BINS = ((0, 0.15), (0.15, 0.4), (0.4, 1.01))


def read(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255


def stats(img, sat):
    t = torch.from_numpy(img).permute(2, 0, 1)[None]
    smooth = F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    resid = (t - smooth)[0].numpy()
    g = smooth[0].mean(0)
    grad = (g[1:, :-1] - g[:-1, :-1]).abs() + (g[:-1, 1:] - g[:-1, :-1]).abs()
    flat = np.zeros(img.shape[:2], bool)
    flat[:-1, :-1] = (grad <= torch.quantile(grad.flatten()[::7], 0.3)).numpy()
    r = resid[:, flat]
    lum = smooth[0].mean(0).numpy()[flat]
    profile = [float(r[:, (lum >= lo) & (lum < hi)].std()) if ((lum >= lo) & (lum < hi)).sum() > 500
               else None for lo, hi in BINS]  # fmt: skip
    return {
        "sigma": blind_sigma(img, np.ones(img.shape[:2], bool)),
        "clip0": float((img <= 0).any(-1).mean()),
        "clip1": float((img >= 1).any(-1).mean()),
        "mean": float(img.mean()),
        "p1": float(np.percentile(img, 1)),
        "p50": float(np.percentile(img, 50)),
        "p99": float(np.percentile(img, 99)),
        "sat": float((sat.max(-1) > 0).mean()),
        "corr_rg": float(np.corrcoef(r[0], r[1])[0, 1]),
        "corr_gb": float(np.corrcoef(r[1], r[2])[0, 1]),
        "std_dark": profile[0], "std_mid": profile[1], "std_bright": profile[2],
    }  # fmt: skip


def main():
    mats = rsblur.matrices()
    ids = json.loads(Path("reports/s0a-subsample.json").read_text())["ids"]
    groups = {"dev-float": [], "dev-8bit": [], "test": []}
    for case in ids:
        clean = read(ROOT / f"train/avg_blur/{case:06d}.png")
        sat = read(ROOT / f"train/sat_mask/{case:06d}.png")
        draw = rsblur.sample(np.random.default_rng(case))
        noisy = rsblur.synthesize(torch.from_numpy(clean), torch.from_numpy(sat), draw, mats,
                                  torch.Generator().manual_seed(case)).numpy()  # fmt: skip
        groups["dev-float"].append(stats(noisy, sat))
        groups["dev-8bit"].append(stats(np.round(noisy * 255) / 255, sat))
    for path in sorted(listing((ROOT / "test/avg_blur").glob("[0-9]*.png"))):
        groups["test"].append(stats(read(path), read(ROOT / f"test/sat_mask/{path.name}")))
    keys = list(groups["test"][0])
    summary = {k: {g: (float(np.median([r[k] for r in rows if r[k] is not None]))
                       if any(r[k] is not None for r in rows) else None)
                   for g, rows in groups.items()} for k in keys}  # fmt: skip
    summary["n"] = {g: len(rows) for g, rows in groups.items()}
    out = Path("reports/s-input-stats.json")
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
