#!/usr/bin/env python3
"""Group the on-disk GyroBlur-Synth training images and draw the dev split (002 A5).

PROTOCOL, fixed by 002 Amendment 1 A5 before this script existed:

  Graph     two images are linked if they share a gyro starting position OR a scene block.
            The release has no scene metadata, so a block is a run of 12 consecutive IDs
            (IDs 1-12, 13-24, ...).
  Groups    connected components (union-find).
  Fallback  if the largest component exceeds 20 % of images: group by scene block only and
            drop from dev every image whose starting position also appears in train.
  Dev       a seeded (seed 0) 10 % of groups, by count.
  Report    the component-size distribution, the dev/train sizes and the rule that applied.

    uv run --frozen python examples/s_groups.py --root data/GyroBlur-Synth
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from gyrorestore.data import listing

BLOCK, DEV_SHARE, FALLBACK_SHARE, SEED = 12, 0.10, 0.20, 0


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def components(ids, starts, block):
    parent = {i: i for i in ids}
    first = {}
    for i in ids:
        for key in (("s", starts[i]), ("b", (i - 1) // block)):
            if key in first:
                parent[find(parent, i)] = find(parent, first[key])
            else:
                first[key] = i
    groups = {}
    for i in ids:
        groups.setdefault(find(parent, i), []).append(i)
    return sorted(groups.values())


def split(ids, starts):
    groups = components(ids, starts, BLOCK)
    largest = max(map(len, groups))
    fallback = largest > FALLBACK_SHARE * len(ids)
    if fallback:
        groups = components(ids, {i: ("own", i) for i in ids}, BLOCK)
    order = list(range(len(groups)))
    random.Random(SEED).shuffle(order)
    dev_groups = sorted(order[: round(DEV_SHARE * len(groups))])
    dev = sorted(i for g in dev_groups for i in groups[g])
    train = sorted(set(ids) - set(dev))
    dropped = []
    if fallback:
        train_starts = {starts[i] for i in train}
        dropped = [i for i in dev if starts[i] in train_starts]
        dev = [i for i in dev if starts[i] not in train_starts]
    return groups, largest, fallback, dev, train, dropped


def demo():
    starts = {1: 5, 2: 6, 13: 5, 14: 9, 25: 7}
    groups = components(sorted(starts), starts, BLOCK)
    assert groups == [[1, 2, 13, 14], [25]], groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/s-groups.json"))
    args = parser.parse_args()
    demo()
    lines = (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ids = sorted(int(p.stem) for p in listing((args.root / "train/sharp").glob("[0-9]*.png")))
    starts = {i: int(lines[i - 1]) for i in ids}
    groups, largest, fallback, dev, train, dropped = split(ids, starts)
    sizes = sorted(map(len, groups))
    report = {
        "images": len(ids),
        "rule": "fallback (scene block only)" if fallback else "union (gyro start OR block)",
        "union_largest_component": largest,
        "union_largest_share": largest / len(ids),
        "groups": len(groups),
        "group_size_histogram": dict(sorted(Counter(sizes).items())),
        "dev_images": len(dev),
        "train_images": len(train),
        "dev_dropped_shared_start": len(dropped),
        "dev_ids": dev,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dev_ids"}, indent=1))


if __name__ == "__main__":
    main()
