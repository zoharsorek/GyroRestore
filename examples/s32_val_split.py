#!/usr/bin/env python3
"""019 §32 val split (auditor): ~10 % of P2 train ids, whole gyro sequences per side, for early
stopping and checkpoint selection only; held and the gates never see it.

    python examples/s32_val_split.py   # writes reports/s32/val_split.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from r30_trust import p2_ids  # noqa: E402
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore.training.splits import group_split, split_record  # noqa: E402

OUT = Path("reports/s32/val_split.json")
FRACTION, SEED = 0.10, 0


def make() -> dict:
    """The split record: P2 train ids grouped by gyro starting position (shared motion = one group).

    Returns: the committable record (val ids, SHA-256, provenance).
    """
    starts, _ = stream(ROOT)
    ids = p2_ids("train")
    train, val = group_split(ids, [starts[c - 1] for c in ids], FRACTION, SEED)
    assert not set(val) & (set(p2_ids("fit")) | set(p2_ids("held"))), "val overlaps fit/held"
    groups = {starts[c - 1] for c in val}
    assert groups.isdisjoint({starts[c - 1] for c in train}), "a gyro sequence straddles the split"
    return split_record(train, val, seed=SEED, fraction=FRACTION, source="p2_ids train",
                        grouping="gyro starting position (S train starting_point.txt)",
                        n_val_groups=len(groups))  # fmt: skip


if __name__ == "__main__":
    record = make()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(record["n_train"], record["n_val"], record["n_val_groups"], record["val_sha256"])
