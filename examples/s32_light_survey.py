#!/usr/bin/env python3
"""019 §32 light-mask survey (auditor ruling 30 Oct; gates the full run): does the binary light
channel mix light-source halos (sharp << y under the mask) with bright surfaces (sharp ≈ y)?

Per S frame (draw 0, the training draw): light fraction of light_y(y); under the mask the gap
mean(sharp) − mean(y) and the fraction of masked pixels with sharp ≥ 0.9 (any channel).
Class: halo (gap < −0.1), surface (|gap| ≤ 0.1), other. Real side: light fraction of the 10 GBR
CALIBRATION scenes only (never R20 / monitor / sealed). Pre-registered decision rule (019):
the refiner's light channel changes before the full run iff surface frames ≥ 10 % of
light-bearing train frames OR the calibration scenes' mean light fraction ≥ 2× S's.

    python examples/s32_light_survey.py OUT [--part i/n] [--gbr DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore import rsblur  # noqa: E402

HALO, SURFACE, SHARP_SAT = -0.1, 0.1, 0.9


def frame_row(case: int, mats) -> dict:
    _, p, _ = tab.draw_of(case, 0)
    noisy, sharp = r27.observed(case, p, mats)
    y = noisy.numpy()
    light = light_y(noisy)
    row = {"case": case, "light_frac": float(light.mean())}
    if light.any():
        s = np.asarray(sharp, np.float32) / 255
        gap = float(s[light].mean() - y[light].mean())
        row |= {
            "gap": gap,
            "sharp_sat_frac": float((s[light] >= SHARP_SAT).any(-1).mean()),
            "class": "halo" if gap < HALO else "surface" if abs(gap) <= SURFACE else "other",
        }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--part", default="0/1")
    ap.add_argument(
        "--gbr", type=Path, help="prepared GyroBlur-Real dir: the 10 calibration scenes"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    part, parts = map(int, args.part.split("/"))
    if args.gbr is not None:
        from r_gyroblur_real import scenes

        cal, _ = scenes(args.gbr)
        rows = []
        for scene in cal:
            from PIL import Image

            y = np.asarray(Image.open(args.gbr / f"{scene}.png").convert("RGB"), np.float32) / 255
            rows.append({"scene": scene, "light_frac": float(light_y(torch.from_numpy(y)).mean())})
        (args.out / "gbr_cal.json").write_text(json.dumps(rows, indent=1) + "\n")
        print("GBR_CAL", json.dumps(rows), flush=True)
        return
    mats = rsblur.matrices()
    for split in ("train", "val"):
        path = args.out / f"{split}_{part:02d}.jsonl"
        done = (
            {json.loads(x)["case"] for x in path.read_text().splitlines()}
            if path.exists()
            else set()
        )
        for case in tab.table_ids(split)[part::parts]:
            if case in done:
                continue
            with path.open("a") as f:
                f.write(json.dumps(frame_row(case, mats)) + "\n")
    print("SURVEY_DONE", part, flush=True)


if __name__ == "__main__":
    main()
