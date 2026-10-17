#!/usr/bin/env python3
"""List the S dev images without a near-duplicate train scene (002 Amendment 2 part 2, C3).

PROTOCOL, fixed before the first run:

  Input     dev_ids from reports/s-dev-split.json; train = the other on-disk images.
  Rule      s_dev_split.thumbnail (imported, not copied); best similarity of each dev
            image to any train image.
  Subset    best similarity <= 0.9 (the complement of the report's "> 0.9" share).
  Check     the share > 0.9 must reproduce the recorded 0.6003 (to 1e-9).
  Output    per-ID best similarity and the subset ID list. Nothing is selected or tuned.

    uv run --frozen python examples/s_dev_scene_subset.py --root data/GyroBlur-Synth
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from s_dev_split import thumbnail  # noqa: E402

from gyrorestore.data import listing

THRESHOLD = 0.9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("reports/s-dev-split.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/s-dev-scene-subset.json"))
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    dev = split["dev_ids"]
    ids = sorted(int(p.stem) for p in listing((args.root / "train/sharp").glob("[0-9]*.png")))
    train = sorted(set(ids) - set(dev))
    load = lambda i: thumbnail(args.root / f"train/sharp/{i:06d}.png")  # noqa: E731
    best = (np.stack([load(i) for i in dev]) @ np.stack([load(i) for i in train]).T).max(1)
    share = float((best > THRESHOLD).mean())
    recorded = split["dev_share_with_train_scene_match"][str(THRESHOLD)]
    assert abs(share - recorded) < 1e-9, (share, recorded)
    subset = [i for i, b in zip(dev, best, strict=True) if b <= THRESHOLD]
    report = {
        "threshold": THRESHOLD,
        "share_above_reproduced": share,
        "subset_size": len(subset),
        "subset_ids": subset,
        "best_similarity": {str(i): float(b) for i, b in zip(dev, best, strict=True)},
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(len(dev), "dev;", len(subset), "with best similarity <=", THRESHOLD)


if __name__ == "__main__":
    main()
