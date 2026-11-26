"""Compare complete reruns with the recorded per-frame scorecards."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from scorecard import read_groups

PANELS = [
    ("synthetic", "gyroblur-synth", "frame", "selected", ["psnr", "ssim"]),
    ("real", "gyroblur-real", "scene", "selected", ["topiq", "niqe"]),
    ("gimbalblur", "gimbalblur", "scene", "blurry", ["psnr", "ssim"]),
    ("gyrovd", "gyrovd-syn", "frame", "gdn", ["psnr", "ssim"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        type=Path,
        help="directory containing synthetic.csv, real.csv, gimbalblur.csv and gyrovd.csv",
    )
    args = parser.parse_args()
    result = {}
    for filename, dataset, identifier, method, metrics in PANELS:
        expected = read_groups(dataset, identifier)[method]
        with (args.runs / (filename + ".csv")).open() as f:
            records = list(csv.DictReader(f))
        fresh = {row.get("frame", row.get("scene")): row for row in records}
        if len(fresh) != len(records) or fresh.keys() != expected.keys():
            raise ValueError(f"{dataset}: missing, additional or duplicate IDs")
        scores = {}
        for m in metrics:
            diffs = [float(row[m]) - float(expected[i][m]) for i, row in fresh.items()]
            scores[m] = dict(
                mean=mean(float(row[m]) for row in records),
                mean_delta=mean(diffs),
                max_absolute_delta=max(map(abs, diffs)),
            )
        result[dataset] = dict(method=method, frames=len(fresh), metrics=scores)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
