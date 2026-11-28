"""Summarize the complete paired single-gain experiment and verify baseline replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scalar_control import load_gain

from gyrorestore.initializer import sha256

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("psnr", "ssim")
METHODS = ("initializer", "scalar", "pre_tree")


def read_unique(path, key):
    with path.open() as stream:
        rows = {}
        for r in csv.DictReader(stream):
            k = key(r)
            if k in rows:
                raise ValueError(f"Duplicate {k} in {path}")
            rows[k] = r
    return rows


def metrics(row, prefix=""):
    return [float(row[prefix + k]) for k in METRICS]


def score_array(rows):
    a = np.array([[metrics(r, m + "_") for m in METHODS] for r in rows])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite score")
    return a


def paired_summary(scores, group_ids):
    groups = np.unique(group_ids)
    indices = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    sizes = np.array([(group_ids == g).sum() for g in groups])
    count = sizes[indices].sum(1)[:, None]
    comparisons = {}
    for k in (1, 2):
        delta = scores[:, k] - scores[:, k - 1]
        sums = np.array([delta[group_ids == g].sum(0) for g in groups])
        draws = sums[indices].sum(1) / count
        comparisons[f"{METHODS[k]}_minus_{METHODS[k - 1]}"] = {
            "mean": delta.mean(0).tolist(),
            "interval95": np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
            "frame_wins": (delta > 0).sum(0).tolist(),
            "frame_ties": (delta == 0).sum(0).tolist(),
            "group_wins": (sums > 0).sum(0).tolist(),
        }
    return {
        "frames": len(scores),
        "groups": len(groups),
        "means": dict(zip(METHODS, scores.mean(0).tolist(), strict=True)),
        "comparisons": comparisons,
    }


def replay(scores, reference):
    delta = scores[:, [0, 2], :] - reference
    maximum = abs(delta).max(0)
    bias = delta.mean(0)
    if not ((maximum <= [0.02, 0.0005]).all() and (abs(bias) <= [0.002, 0.0001]).all()):
        raise ValueError(f"Baseline replay exceeds tolerance: max={maximum}, bias={bias}")
    return {
        "methods": ["initializer", "pre_tree"],
        "max_abs": maximum.tolist(),
        "mean": bias.tolist(),
    }


def source(path):
    bench = ROOT / "benchmarks"
    records = ROOT / "reproduction/records"
    rows = read_unique(path, lambda r: int(r["frame"]))
    ids = list(range(1, 641))
    if sorted(rows) != ids:
        raise ValueError("Expected all 640 source test frames")
    baselines = read_unique(
        bench / "gyroblur-trajectory.csv", lambda r: (int(r["frame"]), r["method"])
    )
    donors = read_unique(records / "trajectory-donors.csv", lambda r: int(r["frame"]))
    group_ids = np.array([int(donors[i]["block"]) for i in ids])
    if len(set(group_ids)) != 13:
        raise ValueError("Expected 13 source gyro-window groups")
    scores = score_array([rows[i] for i in ids])
    reference = np.array(
        [[metrics(baselines[i, m]) for m in ("initializer", "pre_tree")] for i in ids]
    )
    return dict(**paired_summary(scores, group_ids), replay=replay(scores, reference))


def video(path):
    def key(r):
        return r["video"], int(r["frame"])

    rows = read_unique(path, key)
    ref = read_unique(ROOT / "benchmarks/gyrovd-test.csv", key)
    vids = (ROOT / "reproduction/records/gyrovd-test-videos.txt").read_text().splitlines()
    ids = [(v, i) for v in vids for i in range(1, 101)]
    if len(set(vids)) != 77 or set(rows) != set(ids) or set(ref) != set(ids):
        raise ValueError("Expected all 77 videos and 7,700 frames")
    official = np.array([3 <= i <= 98 for v, i in ids])
    if not np.array_equal(official.astype(int), [int(rows[k]["official"]) for k in ids]):
        raise ValueError("Official frame mask mismatch")
    group_ids = np.array([v for v, i in ids])
    scores = score_array([rows[k] for k in ids])
    reference = np.array([[metrics(ref[k], m + "_") for m in ("gdn", "hybrid")] for k in ids])
    return {
        "official": paired_summary(scores[official], group_ids[official]),
        "all_released": paired_summary(scores, group_ids),
        "replay": replay(scores, reference),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("video_csv", type=Path)
    args = parser.parse_args()

    output = {
        "alpha": load_gain(args.fit),
        "metrics": list(METRICS),
        "sha256": {p.name: sha256(p) for p in (args.fit, args.source_csv, args.video_csv)},
        "gyroblur_synth": source(args.source_csv),
        "gyrovd_syn": video(args.video_csv),
    }
    print(json.dumps(output, indent=2, allow_nan=False))
