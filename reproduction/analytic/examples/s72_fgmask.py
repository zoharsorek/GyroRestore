#!/usr/bin/env python3
"""019 §72 B1b automatic object mask (reference-side evaluation only; rule fixed before validation).

fg = 16-px dilation of the union of connected components (8-connected, after a 7×7 closing) of
{max_c |avg_blur − H·X| > 3/255} ∩ support, keeping components ≥ 0.5 % of the crop area.
Validation (pre-registered): against B1's hand foreground (foreground_review ∪ uncertain_band) on
§67's eligible region, IoU ≥ 0.5 on EVERY B1 crop with hand foreground. Also reported: the fg
fraction on crops without hand foreground. Fail → the gate is worded "model-mismatch regions".

    python examples/s72_fgmask.py --out FILE
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_closing, binary_dilation, label

sys.path.insert(0, str(Path(__file__).parent))
from s67_bundle import load_case  # noqa: E402

BUNDLE = Path("../artifacts/forward-attribution-v1")
CASES = [2515, 3514, 3568, 3582, 3699, 3873, 3917, 3974]
THRESH, CLOSE, MIN_FRAC, DILATE = 3 / 255, 7, 0.005, 16


def fg_mask(avg_blur, hx, support):
    r = (avg_blur.double() - hx.double()).abs().amax(0).numpy()
    b = binary_closing((r > THRESH) & support.numpy(), np.ones((CLOSE, CLOSE), bool))
    lab, n = label(b, np.ones((3, 3), bool))
    keep = np.zeros_like(b)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() >= MIN_FRAC * b.size:
            keep |= comp
    return torch.from_numpy(binary_dilation(keep, np.ones((2 * DILATE + 1,) * 2, bool)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    args = a.parse_args()
    rows = {}
    for case in CASES:
        d = load_case(BUNDLE, case)
        m = d["masks"]
        auto = fg_mask(d["stages"]["original_avg_blur"], d["predictions"]["R1_81"],
                       d["operators"]["R1_81"]["support"]) & m["eligible"]  # fmt: skip
        hand = (m["foreground_review"] | m["uncertain_band"]) & m["eligible"]
        inter, union = int((auto & hand).sum()), int((auto | hand).sum())
        rows[case] = dict(hand_fraction=float(hand.sum() / m["eligible"].sum()),
                          auto_fraction=float(auto.sum() / m["eligible"].sum()),
                          iou=inter / union if hand.any() else None)  # fmt: skip
    with_fg = [r["iou"] for r in rows.values() if r["iou"] is not None]
    passed = bool(with_fg) and all(i >= 0.5 for i in with_fg)
    out = dict(rule=__doc__.split("\n\n")[1], cases=rows, validation_pass=passed,
               wording="objects" if passed else "model-mismatch regions")  # fmt: skip
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
