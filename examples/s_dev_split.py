#!/usr/bin/env python3
"""Motion-disjoint S dev split by gyro-timeline segment, with scene overlap measured.

Replaces the A5 rule, whose 12-ID scene blocks have no basis in the release
(`reports/s-groups.json`; the auditor's thumbnail check found no block structure and
scene repeats at irregular ID gaps). To be adopted by 002 Amendment 2 part 2.

PROTOCOL, fixed before the first run:

  Windows   image i uses gyro samples s_i..s_i+10 (11 samples), s_i from the release's
            train starting points, over ALL 14,600 entries, so images downloaded later map
            to the same segments.
  Segments  sort the distinct starts; consecutive starts closer than 11 samples (their
            windows overlap) belong to the same segment. Each segment is a motion unit.
  Dev       shuffle segments with seed 0; take the first ceil(10 %) of segments, then keep
            taking in the same order until dev holds >= 10 % of the on-disk images.
            Everything else is train. No image is discarded.
  Scenes    sharp image -> grayscale, area-resized to 64 x 36, zero-mean, unit-norm;
            similarity = dot product (normalised correlation). Report the share of dev images
            having a train image with similarity > 0.9, and the same share at 0.8 and 0.95.
            The dev split is labelled "motion-disjoint, scene-overlapping". Nothing is
            selected or removed by this measurement.
  Never     reads the S test split.

    uv run --frozen python examples/s_dev_split.py --root data/GyroBlur-Synth
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

from gyrorestore.data import listing

WINDOW, DEV_SHARE, SEED, THUMB = 11, 0.10, 0, (64, 36)
THRESHOLDS = (0.8, 0.9, 0.95)


def segments(starts):
    """Map each distinct start to a segment index; windows that overlap share one."""
    ordered = sorted(set(starts))
    label, current = {}, 0
    for previous, start in zip([None] + ordered[:-1], ordered):
        if previous is not None and start - previous >= WINDOW:
            current += 1
        label[start] = current
    return label, current + 1


def choose_dev(ids, starts, label, count):
    order = list(range(count))
    random.Random(SEED).shuffle(order)
    per_segment = {}
    for i in ids:
        per_segment.setdefault(label[starts[i]], []).append(i)
    dev, taken = [], 0
    for segment in order:
        if taken >= math.ceil(DEV_SHARE * count) and len(dev) >= DEV_SHARE * len(ids):
            break
        dev += per_segment.get(segment, [])
        taken += 1
    return sorted(dev), taken


def thumbnail(path):
    image = Image.open(path).convert("L").resize(THUMB, Image.Resampling.BOX)
    vector = np.asarray(image, dtype=np.float64).ravel()
    vector = vector - vector.mean()
    return vector / max(np.linalg.norm(vector), 1e-12)


def demo():
    label, count = segments([0, 5, 30, 40, 52, 100])
    assert count == 4 and label[0] == label[5] and label[30] == label[40] != label[52]
    ids = list(range(1, 7))
    starts = dict(zip(ids, [0, 5, 30, 40, 52, 100]))
    dev, _ = choose_dev(ids, starts, label, count)
    assert dev and all(
        label[starts[d]] not in {label[starts[t]] for t in set(ids) - set(dev)} for d in dev
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/s-dev-split.json"))
    args = parser.parse_args()
    demo()
    lines = (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    all_starts = [int(x) for x in lines]
    label, count = segments(all_starts)
    ids = sorted(int(p.stem) for p in listing((args.root / "train/sharp").glob("[0-9]*.png")))
    starts = {i: all_starts[i - 1] for i in ids}
    dev, taken = choose_dev(ids, starts, label, count)
    dev_set = set(dev)
    train = [i for i in ids if i not in dev_set]
    assert not {label[starts[i]] for i in dev} & {label[starts[i]] for i in train}
    vectors = np.stack([thumbnail(args.root / f"train/sharp/{i:06d}.png") for i in ids])
    index = {i: k for k, i in enumerate(ids)}
    best = (vectors[[index[i] for i in dev]] @ vectors[[index[i] for i in train]].T).max(1)
    report = {
        "images_on_disk": len(ids),
        "segments_all_starts": count,
        "segments_on_disk": len({label[s] for s in starts.values()}),
        "segments_taken_for_dev": taken,
        "dev_images": len(dev),
        "train_images": len(train),
        "discarded": 0,
        "label": "motion-disjoint, scene-overlapping",
        "dev_share_with_train_scene_match": {str(t): float((best > t).mean()) for t in THRESHOLDS},
        "dev_best_similarity_median": float(np.median(best)),
        "dev_ids": dev,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dev_ids"}, indent=1))


if __name__ == "__main__":
    main()
