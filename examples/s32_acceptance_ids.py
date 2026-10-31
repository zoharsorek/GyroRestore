#!/usr/bin/env python3
"""019 §32 timing fix, held-out acceptance set (auditor condition 1; committed with its ids before
any run): 24 FRESH S-train frames, one per seeded train gyro group (the 11-sample window start),
from groups that contain none of: the s32-dev frames, the val split (VAL_FRAMES), the predictor-init
fit set (reports/s30/fit_uniform.json) or the dev150 monitor subset (reports/u018-subset150.json).
Draw 0; the window is FramePatches' seeded train window (seed = case). The original 24 check-A
patches are listed alongside as the secondary set (case, draw 0, their window).

    python examples/s32_acceptance_ids.py   # writes reports/s32/timing_acceptance_ids.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from s32_landscape import DEV, GYRO  # noqa: E402
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore.training.datasets.frames import FramePatches, frame_paths  # noqa: E402

OUT = Path("reports/s32/timing_acceptance_ids.json")
N, SEED = 24, "s32-timing-acceptance"


def main() -> None:
    starts, _ = stream(ROOT)
    val = set(json.loads(Path("reports/s32/val_split.json").read_text())["val_ids"])
    fit = set(json.loads(Path("reports/s30/fit_uniform.json").read_text())["ids"])
    dev150 = json.loads(Path("reports/u018-subset150.json").read_text())
    dev150 = set(dev150["ids"] if isinstance(dev150, dict) else dev150)
    paths = [p for split in ("train", "val") for p in frame_paths(str(DEV / "frames"), split)]
    dev = {int(torch.load(p, weights_only=False, mmap=True)[0]["case"]) for p in paths}
    used = val | fit | dev150 | dev
    groups: dict[int, list[int]] = {}
    for case in range(1, len(starts) + 1):
        groups.setdefault(int(starts[case - 1]), []).append(case)
    have = {int(f.stem) for f in (ROOT / "train/sharp").glob("[0-9]*.png")}  # local 5,500 subset
    clean = sorted(g for g, cases in groups.items() if not used & set(cases) and have & set(cases))
    rng = random.Random(SEED)
    fresh = sorted(rng.choice(sorted(have & set(groups[g]))) for g in rng.sample(clean, N))
    train = FramePatches(str(DEV / "frames"), "train", GYRO)
    val_ds = FramePatches(str(DEV / "frames"), "val", GYRO)
    secondary = []
    for ds, index in [(train, (i % len(train), 1000 + i)) for i in range(16)] + [
        (val_ds, i) for i in range(8)
    ]:
        item = ds[index]
        secondary.append([int(item["case"]), *(int(v) for v in item["box"])])
    record = {"fresh": fresh, "secondary": secondary, "groups_clean": len(clean),
              "excluded": {"val": len(val), "fit": len(fit), "dev150": len(dev150),
                           "s32_dev": len(dev)},
              "rule": "one case (with local images) per seeded clean train gyro group, draw 0, "
                      "window seed = case",
              "sha256": hashlib.sha256(json.dumps([fresh, secondary]).encode()).hexdigest(),
              }  # fmt: skip
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(len(fresh), len(clean), record["sha256"])


if __name__ == "__main__":
    main()
