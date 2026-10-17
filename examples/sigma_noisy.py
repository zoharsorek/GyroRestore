#!/usr/bin/env python3
"""Re-derive the data-term sigma with our H and GyroDeblurNet's noise synthesis.

Earlier sigma estimates used clean train avg_blur, so they held model error only. The
published pipeline adds saturation and camera noise (gyrorestore.rsblur), and the test
split has them baked in. This is a measurement, not a selection: nothing is tuned on it.

PROTOCOL, fixed before the first run (training pairs only):

  Cases     N training pairs, evenly spaced. Each gets one seeded RSBlur draw
            (numpy and torch seeds = the case number), as a training loader would.
  H         geometry.exposure_homographies over samples s..s+10, sign +1, t_d = 0, at
            the V1 pose count (path_alignment winner).
  Domain    luma of the stored linear RGB (the restorer's input); support = H's valid
            mask minus sat_mask > 0 (light-source regions), reported both ways.
  Report    per case: model floor rms(H x - y_clean); noisy floor rms(H x - y_noisy);
            noise alone rms(y_noisy - y_clean); and the draw's ISO-range parameters.
            Summary: the median of each, the 10-90 % range, and the share of the noisy
            floor's variance that is noise.

    uv run --frozen python examples/sigma_noisy.py --root data/GyroBlur-Synth --limit 40
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import rsblur
from gyrorestore.benchmark import LUMA, K
from gyrorestore.data import listing
from gyrorestore.geometry import exposure_homographies
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur

SPACING = 2.0


def our_operator(stream_t, stream_w, s, shape, count):
    times = torch.tensor((stream_t[s : s + 11] - stream_t[s]) * 1e-9, dtype=torch.float64)
    gyro = torch.tensor(stream_w[s : s + 11], dtype=torch.float64)
    h, w = exposure_homographies(
        times, gyro, torch.tensor(K, dtype=torch.float64), 0.0, float(times[-1]), samples=count
    )
    return MotionBlur(h.float(), w.float(), shape)


def rms(a, mask):
    return float(np.sqrt(np.mean(a[mask] ** 2)))


def run(root, limit, output, ids_file=None):
    root = Path(root)
    sharp_dir, blur_dir, sat_dir = (root / f"train/{d}" for d in ("sharp", "avg_blur", "sat_mask"))
    found = sorted(p.stem for p in listing(sharp_dir.glob("*.png")) if (blur_dir / p.name).exists())
    ids = [found[i] for i in np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)]
    if ids_file:  # 019 §10 step 0: an explicit case list (e.g. the 018 dev subset)
        ids = [f"{int(c):06d}" for c in json.loads(Path(ids_file).read_text())["ids"]]
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in rows], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in rows])
    read = lambda p: np.array(Image.open(p).convert("RGB"), np.float32) / 255  # noqa: E731
    mats = rsblur.matrices()
    keys = ("model", "noisy", "noise", "model_all", "noisy_all")
    per_case = {k: [] for k in keys}
    draws = []
    for case in ids:
        sharp, clean, sat = (read(d / f"{case}.png") for d in (sharp_dir, blur_dir, sat_dir))
        s = starts[int(case) - 1]
        count = len(
            generate(stream_t[s : s + 11], stream_w[s : s + 11], K, clean.shape[:2])
            .operator(spacing=SPACING, intrinsics=K)
            .weights
        )
        op = our_operator(stream_t, stream_w, s, clean.shape[:2], count)
        draw = rsblur.sample(np.random.default_rng(int(case)))
        g = torch.Generator().manual_seed(int(case))
        noisy = rsblur.synthesize(torch.from_numpy(clean), torch.from_numpy(sat), draw, mats, g)
        with torch.no_grad():
            pred = op.forward(torch.from_numpy(sharp @ LUMA)[None]).numpy()[0]
        y_clean, y_noisy = clean @ LUMA, noisy.numpy() @ LUMA
        valid = op.mask.numpy()
        mask = valid & ~(sat.max(axis=-1) > 0)
        per_case["model"].append(rms(pred - y_clean, mask))
        per_case["noisy"].append(rms(pred - y_noisy, mask))
        per_case["noise"].append(rms(y_noisy - y_clean, mask))
        per_case["model_all"].append(rms(pred - y_clean, valid))
        per_case["noisy_all"].append(rms(pred - y_noisy, valid))
        draws.append(vars(draw))
        print(case, " ".join(f"{k} {per_case[k][-1]:.5f}" for k in keys), flush=True)
    summary = {
        k: {
            "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)),
        }
        for k, v in per_case.items()
    }
    noisy, noise = np.array(per_case["noisy"]), np.array(per_case["noise"])
    summary["noise_share_of_noisy_variance_median"] = float(np.median(noise**2 / noisy**2))
    report = {"cases": len(ids), "summary": summary, "per_case": {"ids": ids, **per_case},
              "draws": draws}  # fmt: skip
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/GyroBlur-Synth")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output", default="reports/sigma-noisy.json")
    parser.add_argument("--ids-file", help='JSON with an "ids" list; overrides --limit')
    args = parser.parse_args()
    run(args.root, args.limit, args.output, args.ids_file)
