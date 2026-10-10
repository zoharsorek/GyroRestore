#!/usr/bin/env python3
"""Where is the V1 model residual? Localised (moving objects) vs diffuse (global mismatch).

PROTOCOL (committed before any residual map is computed; auditor's design after the V1
sigma diagnostic, ee8ab6f):

  Frames    the 20 calibration frames of reports/v1-a2-calibration.json (in-sample).
  Residual  r = M (H_cal x_gt - y), linear domain, H with camera_from_imu diag(1, -1, -1),
            t_d = +5 ms, the frame's pose count; per-pixel energy e = sum over RGB of r^2
            on the valid-mask support.
  Shares    per frame: the fraction of total e held by the top 5 % and top 20 % of support
            pixels. Reference: the same shares for white Gaussian noise of the frame's
            residual rms on the same support (seed 0). For chi-square(3) energy they are
            ~0.17 / ~0.48, NOT 0.05 / 0.20 (correction to the auditor's sketch, stated here
            before computing).
  Verdict   LOCALISED   iff median top-5 % share >= 0.40 (auditor's threshold);
            DIFFUSE     iff median top-20 % share <= white-noise top-20 % share + 0.10;
            otherwise INTERMEDIATE. Both shares are reported either way.
  Panels    x_gt (sRGB, half resolution) with the top-5 % pixels in red, first 6 frames.
  Never     restores anything; no V1 like-for-like, val/test or 016 frame is read.

    uv run --frozen python examples/v1_residual_map.py --root SUBSET_DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import gate_g  # noqa: E402

T_D = 0.005
OUT = Path("reports/v1-residual-map")


def shares(energy):
    ordered = np.sort(energy)[::-1]
    total = ordered.sum()
    return [float(ordered[: int(round(q * len(ordered)))].sum() / total) for q in (0.05, 0.20)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    picks = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"]
    OUT.mkdir(parents=True, exist_ok=True)
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = T_D
    rng = np.random.default_rng(0)
    rows = []
    for n, pick in enumerate(picks):
        frame = gate_g.Frame(args.root / "GyroVD_Syn_train" / pick["video"], pick["index"], device)
        frame.poses = gate_g.pose_count(
            frame.times, frame.rates, frame.k, frame.start, frame.end, frame.shape,
            camera_from_imu=frame.align, nuisance=nuisance,
        )  # fmt: skip
        with torch.no_grad():
            op = frame.operator(nuisance, None)
            residual = (op.forward(frame.x) - frame.y).cpu().numpy()
        support = op.mask.cpu().numpy()
        energy = np.square(residual).sum(0)[support]
        noise = np.square(rng.normal(0, np.sqrt(energy.mean() / 3), (energy.size, 3))).sum(1)
        top5, top20 = shares(energy)
        white5, white20 = shares(noise)
        rows.append({"video": pick["video"], "index": pick["index"], "top5": top5,
                     "top20": top20, "white_top5": white5, "white_top20": white20})  # fmt: skip
        print(n, f"top5 {top5:.3f} top20 {top20:.3f} (white {white5:.3f} {white20:.3f})")
        if n < 6:
            full = np.zeros(frame.shape)
            full[support] = np.square(residual).sum(0)[support]
            hot = full >= np.quantile(energy, 0.95)
            image = gate_g.srgb_bytes(frame.x).copy()
            image[hot] = (0.4 * image[hot] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
            Image.fromarray(image).resize((image.shape[1] // 2, image.shape[0] // 2)).save(
                OUT / f"{n}_top5.png"
            )
    median = {
        k: float(np.median([r[k] for r in rows])) for k in rows[0] if k.startswith(("top", "white"))
    }
    if median["top5"] >= 0.40:
        verdict = "LOCALISED"
    elif median["top20"] <= median["white_top20"] + 0.10:
        verdict = "DIFFUSE"
    else:
        verdict = "INTERMEDIATE"
    (OUT / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (OUT / "summary.json").write_text(
        json.dumps({"median": median, "verdict": verdict}, indent=1) + "\n"
    )
    print(json.dumps({"median": median, "verdict": verdict}, indent=1))


if __name__ == "__main__":
    main()
