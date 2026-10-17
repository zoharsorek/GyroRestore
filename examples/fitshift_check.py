#!/usr/bin/env python3
"""019 §11a: does the fit-shift conversion beat dense2px on forward fidelity? (rule a31addc)

(i)  the §10c fidelity protocol: 10 dev cases random.Random("s-fair-fid"), eval seeds case + 1e6,
     truth T_d H_dense(g+n) T_-d; median forward rms on sharp luma over the common valid mask,
     for dense2px and fitshift.
(ii) the §11 (1) A/B on its 20 train draws (random.Random("r1-path"), seeds case + 2e6) with
     decode_fair = fitshift: A = rms(dense_fair - fitshift), B = rms(clean - fitshift).
WINS iff median (i) <= 0.5 x 0.0111 (dense2px's frozen value) AND median A/B <= 0.5.

    uv run python examples/fitshift_check.py
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from s_fair_eval import (  # noqa: E402
    ROOT,
    SEED_OFFSET,
    SHAPE,
    converted,
    dense_truth,
    stream,
    window,
)

from gyrorestore.benchmark import LUMA, K  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.motion_field import encode, generate  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import centre_shift, supplement_corruption  # noqa: E402

FROZEN_DENSE2PX = 0.01106002414599061  # reports/s-fair-conversion.json median
TRAIN_SEED_OFFSET = 2_000_000


def operators(case, seed_offset, starts, st):
    t_ns, rates = window(case, starts, st)
    n, d = supplement_corruption(11, np.random.default_rng(case + seed_offset))
    vectors = encode(centre_shift(generate(t_ns, rates + n, K, SHAPE).point_homographies, d), SHAPE)
    t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
    g = torch.tensor(rates, dtype=torch.float64)
    count = pose_count(t, g, u018_pilot.K64, 0.0, float(t[-1]), SHAPE)
    ops = {
        "truth": dense_truth(t_ns, rates, n, d),
        "dense2px": converted(vectors, "dense2px"),
        "fitshift": converted(vectors, "fitshift"),
        "clean": exposure_homographies(t, g, u018_pilot.K64, 0.0, float(t[-1]), samples=count),
    }
    return {
        k: MotionBlur(h.float(), w.float(), SHAPE, cache_entries=0) for k, (h, w) in ops.items()
    }


def rms_table(case, ops):
    sharp = np.asarray(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32)
    x = torch.from_numpy(sharp / 255 @ LUMA)[None]
    with torch.no_grad():
        out = {k: op.forward(x)[0].numpy() for k, op in ops.items()}
    mask = np.logical_and.reduce([op.mask.numpy() for op in ops.values()])

    def rms(a, b):
        return float(np.sqrt(np.mean((out[a] - out[b])[mask] ** 2)))

    return rms


def main():
    starts, st = stream()
    dev = json.loads(Path("reports/s-fair-seeds.json").read_text())["dev"]
    fid_cases = sorted(random.Random("s-fair-fid").sample(sorted(int(c) for c in dev), 10))
    fid = []
    for case in fid_cases:
        rms = rms_table(case, operators(case, SEED_OFFSET, starts, st))
        fid.append(
            {
                "case": case,
                "dense2px": rms("dense2px", "truth"),
                "fitshift": rms("fitshift", "truth"),
            }
        )
        print("FID", json.dumps(fid[-1]), flush=True)
    train = sorted(
        int(c) for c in json.loads(Path("reports/s-fair-seeds.json").read_text())["train"]
    )
    ab = []
    for case in sorted(random.Random("r1-path").sample(train, 20)):
        rms = rms_table(case, operators(case, TRAIN_SEED_OFFSET, starts, st))
        ab.append({"case": case, "A": rms("truth", "fitshift"), "B": rms("clean", "fitshift")})
        print("AB", json.dumps(ab[-1]), flush=True)
    med_fid = float(np.median([r["fitshift"] for r in fid]))
    med_ab = float(np.median([r["A"] / r["B"] for r in ab]))
    summary = {
        "median_fid_fitshift": med_fid,
        "median_fid_dense2px_rerun": float(np.median([r["dense2px"] for r in fid])),
        "frozen_dense2px": FROZEN_DENSE2PX,
        "median_A_over_B": med_ab,
        "wins": bool(med_fid <= 0.5 * FROZEN_DENSE2PX and med_ab <= 0.5),
    }
    Path("reports/fitshift-check.json").write_text(
        json.dumps({"summary": summary, "fidelity": fid, "ab": ab}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
