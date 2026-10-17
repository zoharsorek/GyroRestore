#!/usr/bin/env python3
"""019 §11 (1): may R1 train on the dense S-fair H, or must it train through the eval path?

PROTOCOL (auditor, 17 Oct; local, free; nothing restored or selected): 20 S train cases,
random.Random("r1-path").sample of the non-dev train ids; corruption from the R1 training stream
default_rng(case + 2_000_000) (eval seeds are case + 1_000_000). Forward rms on the sharp luma over
the common valid mask of the three operators:
  A = rms(H_dense_fair - H_decode_fair)   path mismatch (dense T_d H(g+n) T_-d vs decode/dense2px)
  B = rms(H_clean - H_decode_fair)        the corruption R1 must learn to absorb
Rule: the dense path is OK for training iff median A <= 0.2 x median B.

    uv run python examples/r1_path_check.py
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
from s_fair_eval import ROOT, SHAPE, converted, dense_truth, stream, window  # noqa: E402

from gyrorestore.benchmark import LUMA, K  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.motion_field import encode, generate  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import centre_shift, supplement_corruption  # noqa: E402

TRAIN_SEED_OFFSET = 2_000_000


def main():
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    seeds = json.loads(Path("reports/s-fair-seeds.json").read_text())
    train = sorted(int(c) for c in seeds["train"])
    assert not dev & set(train)
    cases = sorted(random.Random("r1-path").sample(train, 20))
    starts, st = stream()
    rows = []
    for case in cases:
        t_ns, rates = window(case, starts, st)
        n, d = supplement_corruption(11, np.random.default_rng(case + TRAIN_SEED_OFFSET))
        vectors = encode(
            centre_shift(generate(t_ns, rates + n, K, SHAPE).point_homographies, d), SHAPE
        )
        t = torch.tensor((t_ns - t_ns[0]) * 1e-9, dtype=torch.float64)
        g = torch.tensor(rates, dtype=torch.float64)
        count = pose_count(t, g, u018_pilot.K64, 0.0, float(t[-1]), SHAPE)
        ops = {
            "dense_fair": dense_truth(t_ns, rates, n, d),
            "decode_fair": converted(vectors, "dense2px"),
            "clean": exposure_homographies(t, g, u018_pilot.K64, 0.0, float(t[-1]), samples=count),
        }
        ops = {
            k: MotionBlur(h.float(), w.float(), SHAPE, cache_entries=0) for k, (h, w) in ops.items()
        }
        sharp = (
            np.asarray(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32)
            / 255
        )
        x = torch.from_numpy(sharp @ LUMA)[None]
        with torch.no_grad():
            out = {k: op.forward(x)[0].numpy() for k, op in ops.items()}
        mask = (
            ops["dense_fair"].mask.numpy()
            & ops["decode_fair"].mask.numpy()
            & ops["clean"].mask.numpy()
        )
        diff_a = out["dense_fair"] - out["decode_fair"]
        diff_b = out["clean"] - out["decode_fair"]
        a_rms = float(np.sqrt(np.mean(diff_a[mask] ** 2)))
        b_rms = float(np.sqrt(np.mean(diff_b[mask] ** 2)))
        rows.append({"case": case, "A": a_rms, "B": b_rms})
        print("CASE", json.dumps(rows[-1]), flush=True)
    a, b = np.median([r["A"] for r in rows]), np.median([r["B"] for r in rows])
    summary = {
        "median_A": float(a),
        "median_B": float(b),
        "ratio": float(a / b),
        "dense_path_ok": bool(a <= 0.2 * b),
    }
    Path("reports/r1-path-check.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
