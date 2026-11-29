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


def report_video_test():
    with (BENCHMARKS / "gyrovd-test.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["official"] == "1"]
    print("gyrovd-test", "official", "psnr", "ssim", sep="\t")
    for arm in ("observed", "gdn", "hybrid", "trees"):
        values = [mean(float(row[f"{arm}_{m}"]) for row in rows) for m in ("psnr", "ssim")]
        print(arm, len(rows), *(f"{v:.5f}" for v in values), sep="\t")


def main():
    for dataset, identifier, metrics in PROTOCOLS:
        for split in [None, "sealed"] if dataset == "gyroblur-real" else [None]:
            print(
                dataset,
                split or ("development" if dataset == "gyrovd-syn" else "all"),
                *metrics,
                sep="\t",
            )
            for arm, rows in read_groups(dataset, identifier, split).items():
                means = [mean(float(r[m]) for r in rows.values()) for m in metrics]
                print(arm, len(rows), *(f"{v:.5f}" for v in means), sep="\t")

    report_video_test()


if __name__ == "__main__":
    main()
