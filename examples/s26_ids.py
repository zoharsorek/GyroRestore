#!/usr/bin/env python3
"""019 §26 learned-net training ids (S only; auditor 0c49ce3). Asserts every exclusion against the
committed lists, then draws 600 train + 60 held-out S-train frames (seeded), 2 samples each.

    python examples/s26_ids.py   # writes reports/s26/train_ids.json, prints the sorted-id SHA-256
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from monitor_cache import smoke_dev  # noqa: E402

S_TRAIN = Path("/Volumes/PortableSSD/Zohar Research/repo-data/GyroBlur-Synth/train/sharp")
OUT = Path("reports/s26/train_ids.json")
TRAIN, HELD, PER_FRAME = 600, 60, 2


def excluded():
    split = json.loads(Path("reports/s-dev-split.json").read_text())
    dev = set(split["dev_ids"])
    dev150 = {int(m) for m in re.findall(r"train/sharp/(\d{6})\.png",
                                         Path("reports/dev150-pack.json").read_text())}  # fmt: skip
    subset150 = set(json.loads(Path("reports/u018-subset150.json").read_text())["ids"])
    s50 = set(smoke_dev(50))
    assert len(dev) == 583 and len(s50) == 50
    return {"dev583": dev, "dev150_pack": dev150, "subset150": subset150, "s50": s50}


def main():
    on_disk = sorted(int(p.stem) for p in S_TRAIN.glob("[0-9]*.png"))
    assert len(on_disk) == 5500, len(on_disk)
    banned = excluded()
    pool = sorted(set(on_disk).difference(*banned.values()))
    picked = random.Random("s26-net-ids").sample(pool, TRAIN + HELD)
    train, held = sorted(picked[:TRAIN]), sorted(picked[TRAIN:])
    for name, ids in banned.items():
        assert not ids & set(picked), name
    # V1 and GBR are other datasets (other folders); S-test is GyroBlur-Synth/test, never read.
    assert S_TRAIN.parent.name == "train" and "test" not in S_TRAIN.parts
    blob = json.dumps({"train": train, "held_out": held}, sort_keys=True).encode()
    record = {"source": str(S_TRAIN), "pool": len(pool), "excluded_sizes": {k: len(v) for k, v in
              banned.items()}, "per_frame": PER_FRAME, "train": train, "held_out": held,
              "n_train_samples": TRAIN * PER_FRAME, "n_held_samples": HELD * PER_FRAME,
              "sha256_sorted_ids": hashlib.sha256(blob).hexdigest()}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print("pool", len(pool), record["excluded_sizes"], "sha", record["sha256_sorted_ids"])


if __name__ == "__main__":
    main()
