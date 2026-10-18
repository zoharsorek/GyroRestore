#!/usr/bin/env python3
"""019 §12 unshift replication (auditor rule, committed before output): see the doc.

uv run python examples/unshift_replication.py --finetuned A7_END --drunet DRUNET --out DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s_fair_eval import fair_field, stream, window  # noqa: E402
from shift_model_check import fit_shift, rotation_defect  # noqa: E402
from unshift_check import fidelity, restore  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.motion_field import decode  # noqa: E402

CASES = [151, 417, 938, 1260, 1271, 1385, 1467, 1864, 2081, 2085, 2206, 2396, 2409, 3658, 4275,
         4613, 5123, 5168, 5270, 5355]  # fmt: skip
GATE_T = 2.9e-6


def fit(case, starts, st):
    vectors, _, _ = fair_field(case, *window(case, starts, st))
    poses, k = decode(vectors).point_homographies, np.array(K)
    d = fit_shift(poses, k)
    return {"d_fit": d.tolist(), "r": float(np.sqrt(np.mean(rotation_defect(d, poses, k) ** 2)))}


def bootstrap_low(x, draws=10_000):
    rng = np.random.default_rng(0)
    return float(np.percentile([np.mean(rng.choice(x, len(x))) for _ in range(draws)], 2.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    starts, st = stream()
    per = {c: fidelity(c, starts, st) | fit(c, starts, st) for c in CASES}
    for row in per.values():
        print("CASE", json.dumps(row), flush=True)
    dense, unshift = restore(args, "dense2px", CASES), restore(args, "unshift", CASES)
    delta = [unshift[c]["fair_psnr"] - dense[c]["fair_psnr"] for c in CASES]
    gated = [d if per[c]["r"] <= GATE_T else 0.0 for c, d in zip(CASES, delta, strict=True)]
    mean, low = float(np.mean(delta)), bootstrap_low(delta)
    summary = {
        "cases": CASES,
        "delta": delta,
        "mean_delta": mean,
        "ci95_low": low,
        "positive": int(sum(x > 0 for x in delta)),
        "pass": bool(mean >= 0.2 and low > 0),
        "gated_mean_delta": float(np.mean(gated)),
        "gated_applied": int(sum(per[c]["r"] <= GATE_T for c in CASES)),
        "unshift_fid_worse_and_restore_worse": int(
            sum((per[c]["unshift"] > per[c]["dense2px"]) and d < 0 for c, d in zip(CASES, delta, strict=True))
        ),
        "unshift_fid_worse": int(sum(per[c]["unshift"] > per[c]["dense2px"] for c in CASES)),
    }  # fmt: skip
    Path("reports/unshift-replication.json").write_text(
        json.dumps({"summary": summary, "per_case": per}, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
