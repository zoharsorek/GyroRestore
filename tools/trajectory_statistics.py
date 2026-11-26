"""Paired scores and gyro-window group-bootstrap intervals for the full test intervention."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONTROL_ARMS = (
    "initializer",
    "image",
    "pre_tree",
    "hybrid_image",
    "measured",
    "donor",
    "donor_equal_length",
    "scale_0",
    "scale_half",
    "scale_one_half",
)


def read_panel(score_file, donor_file):
    with score_file.open() as f:
        scores = {arm: {} for arm in CONTROL_ARMS}
        for row in csv.DictReader(f):
            arm, i = row["method"], int(row["frame"])
            if i in scores[arm]:
                raise ValueError(f"Duplicate record for {arm}, frame {i}")
            values = [float(row[k]) for k in ("psnr", "ssim")]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {arm}, frame {i}")
            scores[arm][i] = values
    with donor_file.open() as f:
        donors = list(csv.DictReader(f))
    ids = list(range(1, 641))
    if any(set(panel) != set(ids) for panel in scores.values()):
        raise ValueError("The official experiment requires all 640 frames in every arm")
    if sorted(int(d["frame"]) for d in donors) != ids:
        raise ValueError("Incomplete donor manifest")
    donors.sort(key=lambda d: int(d["frame"]))
    if any(d["block"] == d["donor_block"] or d["frame"] == d["donor"] for d in donors):
        raise ValueError("Invalid donor assignment")
    return {arm: np.array([v[i] for i in ids]) for arm, v in scores.items()}, donors


def summary(score_file, donor_file):
    scores, donors = read_panel(score_file, donor_file)
    tags = np.array([int(d["block"]) for d in donors])
    groups = np.unique(tags)
    ids = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    sizes = np.array([sum(tags == g) for g in groups])
    totals = sizes[ids].sum(1, keepdims=True)
    contrasts = {}
    pairs = [("measured", other) for other in scores if other != "measured"]
    pairs += [("image", "initializer"), ("hybrid_image", "pre_tree"), ("pre_tree", "initializer")]
    for a, b in pairs:
        delta = scores[a] - scores[b]
        sums = np.array([delta[tags == g].sum(0) for g in groups])
        bootstrap = sums[ids].sum(1) / totals
        intervals = np.percentile(bootstrap, [2.5, 97.5], axis=0)
        contrasts[a + "-" + b] = {
            k: dict(
                mean=float(delta[:, j].mean()),
                median=float(np.median(delta[:, j])),
                interval=intervals[:, j].tolist(),
                wins=int((delta[:, j] > 0).sum()),
                positive_blocks=int((sums[:, j] > 0).sum()),
            )
            for j, k in enumerate(("psnr", "ssim"))
        }
    sizes_ratio = np.array([float(r["donor_length"]) / float(r["length"]) for r in donors])
    return dict(
        n=len(donors),
        groups=len(groups),
        distinct_donors=len({d["donor"] for d in donors}),
        median_abs_length_difference_percent=float(100 * np.median(abs(sizes_ratio - 1))),
        p95_abs_length_difference_percent=float(100 * np.percentile(abs(sizes_ratio - 1), 95)),
        means={
            k: dict(zip(("psnr", "ssim"), v.mean(0).tolist(), strict=True))
            for k, v in scores.items()
        },
        contrasts=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("donors", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.scores, args.donors), indent=2))
