#!/usr/bin/env python3
"""Draw the S0(a) development subsample: 2 dev images per dev gyro segment.

PROTOCOL, fixed before the first run (auditor answer F4, 10 October 2026):

  Input     dev_ids from reports/s-dev-split.json; segments from s_dev_split.segments
            over all 14,600 train starting points (imported, not copied).
  Draw      for each of the 30 dev segments in ascending segment order, random.Random(0)
            samples 2 of its dev images (all of them if it has fewer than 2).
  Grouping  S0(a) bootstraps by segment, the grouping unit, never by image.
  Row       the ≤ 0.9 scene subset (reports/s-dev-scene-subset.json) restricted to these
            IDs is reported as "descriptive, small n"; it is not oversampled.
  Scope     non-confirmatory development; favours GyroDeblurNet (002 Amendment 2 part 1 B3).
            The B2 grid and the A9 sigma check run on full dev, not on this subsample.

    uv run --frozen python examples/s0a_subsample.py --root data/GyroBlur-Synth
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from s_dev_split import segments  # noqa: E402

PER_SEGMENT, SEED = 2, 0


def draw(dev, starts, label):
    by_segment = {}
    for i in dev:
        by_segment.setdefault(label[starts[i]], []).append(i)
    rng = random.Random(SEED)
    chosen = {}
    for segment in sorted(by_segment):
        members = sorted(by_segment[segment])
        chosen[segment] = sorted(rng.sample(members, min(PER_SEGMENT, len(members))))
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/s0a-subsample.json"))
    args = parser.parse_args()
    lines = (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    starts = {i + 1: int(x) for i, x in enumerate(lines)}
    label, _ = segments(list(starts.values()))
    dev = json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"]
    chosen = draw(dev, starts, label)
    ids = sorted(i for members in chosen.values() for i in members)
    scene = set(json.loads(Path("reports/s-dev-scene-subset.json").read_text())["subset_ids"])
    report = {
        "segments": len(chosen),
        "images": len(ids),
        "segment_of": {str(i): s for s, members in chosen.items() for i in members},
        "ids": ids,
        "scene_subset_ids": sorted(set(ids) & scene),
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(
        len(chosen),
        "segments;",
        len(ids),
        "images;",
        len(report["scene_subset_ids"]),
        "in the <= 0.9 scene row",
    )


if __name__ == "__main__":
    main()
