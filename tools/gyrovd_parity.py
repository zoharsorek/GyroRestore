"""Check CUDA/MPS score drift before resuming the frozen GyroVD test on another device."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("observed", "gdn", "hybrid", "trees")
VIDEO = "0419/VID_20250419_163412"


def read(path):
    rows = {method: {} for method in METHODS}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            i = int(r["frame"])
            scores = rows[r["method"]]
            if r["video"] != VIDEO or i in scores or int(r["official"]) != int(3 <= i <= 98):
                raise ValueError(f"Duplicate or misidentified row in {path}")
            scores[i] = (float(r["psnr"]), float(r["ssim"]))
    ids = list(range(1, 101))
    if any(set(v) != set(ids) for v in rows.values()):
        raise ValueError("Parity requires the same 100 frames and four methods on both backends")
    arrays = {k: np.array([v[i] for i in ids]) for k, v in rows.items()}
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite score")
    return arrays


def report(mac, cuda):
    a, b = read(mac), read(cuda)
    results = {}
    for m in METHODS:
        delta = b[m] - a[m]
        maximum, mean = abs(delta).max(0), delta.mean(0)
        passed = bool((maximum <= [0.02, 0.0005]).all() and (abs(mean) <= [0.002, 0.0001]).all())
        if m == "observed":
            passed = passed and bool((maximum <= [0.00001, 0.000002]).all())
        results[m] = dict(max_abs=maximum.tolist(), mean=mean.tolist(), passed=passed)
    return dict(
        video=VIDEO,
        frames=100,
        metrics=["psnr", "ssim"],
        methods=results,
        passed=all(v["passed"] for v in results.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mac", type=Path)
    parser.add_argument("cuda", type=Path)
    args = parser.parse_args()
    result = report(args.mac, args.cuda)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
