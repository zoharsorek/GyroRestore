"""Recompute published means from paired benchmark rows using the standard library."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
PROTOCOLS = [
    ("gyroblur-synth", "frame", ["psnr", "ssim"]),
    ("gyroblur-real", "scene", ["topiq", "niqe"]),
    ("gimbalblur", "scene", ["psnr", "ssim"]),
    ("gyrovd-syn", "frame", ["psnr", "ssim", "lpips"]),
]


def read_groups(dataset, id_field, split=None):
    groups = defaultdict(dict)
    with (BENCHMARKS / f"{dataset}.csv").open() as f:
        for row in csv.DictReader(f):
            if split and row["split"] != split:
                continue
            arm = groups[row["method"]]
            idx = row[id_field]
            if idx in arm:
                raise ValueError(f"Duplicate {dataset} {idx} {row['method']}")
            arm[idx] = row
    return groups


def main():
    for dataset, identifier, metrics in PROTOCOLS:
        for split in [None, "sealed"] if dataset == "gyroblur-real" else [None]:
            print(dataset, split or "all", *metrics, sep="\t")
            for arm, rows in read_groups(dataset, identifier, split).items():
                means = [mean(float(r[m]) for r in rows.values()) for m in metrics]
                print(arm, len(rows), *(f"{v:.5f}" for v in means), sep="\t")


if __name__ == "__main__":
    main()
