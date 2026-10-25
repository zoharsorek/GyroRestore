#!/usr/bin/env python3
"""019 §30 P2 ids: ALL usable S-train frames (same exclusions as s26_ids), seeded order.
fit = the 20 σ*/c-fit frames, held = 5% held-out, train = the rest IN SAMPLE ORDER (the pilot is
its first shards, the full run continues the same list).

    python examples/s30_ids.py   # writes reports/s30/p2_ids.json, prints the SHA-256
"""

import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from s26_ids import S_TRAIN, excluded  # noqa: E402

OUT = Path("reports/s30/p2_ids.json")
FIT, HELD_FRAC = 20, 0.05


def blob(record):
    return json.dumps({k: record[k] for k in ("fit", "held", "train")}, sort_keys=True).encode()


def main():
    on_disk = sorted(int(p.stem) for p in S_TRAIN.glob("[0-9]*.png"))
    assert len(on_disk) == 5500, len(on_disk)
    banned = excluded()
    pool = sorted(set(on_disk).difference(*banned.values()))
    order = random.Random("s30-p2-ids").sample(pool, len(pool))
    n_held = round(HELD_FRAC * len(pool))
    record = {
        "source": str(S_TRAIN),
        "pool": len(pool),
        "excluded_sizes": {k: len(v) for k, v in banned.items()},
        "fit": sorted(order[:FIT]),
        "held": sorted(order[FIT : FIT + n_held]),
        "train": order[FIT + n_held :],  # NOT sorted: this is the sample order
    }
    picked = set(order)
    for name, ids in banned.items():
        assert not ids & picked, name
    assert len(picked) == len(pool) and "test" not in S_TRAIN.parts
    record["sha256"] = hashlib.sha256(blob(record)).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print("pool", len(pool), "fit", FIT, "held", n_held, "train", len(record["train"]))
    print("sha", record["sha256"])


if __name__ == "__main__":
    main()
