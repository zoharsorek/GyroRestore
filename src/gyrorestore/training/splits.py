"""Group-level split: whole groups (e.g. a shared gyro sequence) fall on one side, seeded."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Hashable, Sequence

import numpy as np


def group_split(
    ids: Sequence[int], groups: Sequence[Hashable], fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Assign whole groups to val until it holds about `fraction` of the ids.

    ids: sample ids.
    groups: one group key per id; ids sharing a key never straddle the split.
    fraction: target share of ids in val.
    seed: permutation seed over the sorted group keys.
    Returns: (train ids, val ids), each sorted.
    """
    if len(ids) != len(groups):
        raise ValueError("one group per id")
    keys = sorted(set(groups), key=repr)
    order = np.random.default_rng(seed).permutation(len(keys))
    members: dict[Hashable, list[int]] = {}
    for i, g in zip(ids, groups, strict=True):
        members.setdefault(g, []).append(int(i))
    val: list[int] = []
    for k in order:
        if len(val) >= fraction * len(ids):
            break
        val += members[keys[k]]
    chosen = set(val)
    return sorted(i for i in ids if i not in chosen), sorted(val)


def split_record(train: Sequence[int], val: Sequence[int], **meta: object) -> dict:
    """A committable record of the split, with the SHA-256 of the val id list.

    train: training ids.
    val: validation ids.
    meta: provenance (seed, fraction, grouping, source).
    Returns: the JSON-ready record.
    """
    blob = json.dumps(sorted(int(i) for i in val)).encode()
    return {
        "n_train": len(train),
        "n_val": len(val),
        "val_ids": sorted(int(i) for i in val),
        "val_sha256": hashlib.sha256(blob).hexdigest(),
        **meta,
    }
