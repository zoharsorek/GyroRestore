#!/usr/bin/env python3
"""019 §32 decision 2: the chain-sample ids, drawn from r27's committed frames minus every frame the
val split, the predictor fit or the P2 held set (gates 1/R) uses (-> reports/s32/...json).

    python examples/s32_chain_ids.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from r30_trust import p2_ids  # noqa: E402

OUT = Path("reports/s32/chain_sample_ids.json")
SIZES = {"train": 150, "val": 30, "held": 30}  # val = the refiner's selection split


def banned() -> set[int]:
    """Frames the chain samples must never use."""
    val = json.loads(Path("reports/s32/val_split.json").read_text())["val_ids"]
    return set(val) | set(p2_ids("fit")) | set(p2_ids("held"))


def lists() -> dict[str, list[int]]:
    """First non-banned committed frames: train then val from r27 train, held from r27 held-out."""
    out = banned()
    train = [i for i in r27.committed_ids("train") if i not in out]
    held = [i for i in r27.committed_ids("held") if i not in out]
    n = SIZES
    return {"train": train[: n["train"]], "val": train[n["train"] : n["train"] + n["val"]],
            "held": held[: n["held"]]}  # fmt: skip


def draws_note(draws: int) -> str:
    """How the ids become samples (r27's draws; the SHA covers this note too)."""
    return (f"each case x draws {{{', '.join(map(str, range(draws)))}}}: "
            f"perturb.sample(random.Random(\"r27-{{case}}-{{draw}}\"))")  # fmt: skip


def sha(ids: dict[str, list[int]], note: str) -> str:
    return hashlib.sha256(json.dumps([ids, note], sort_keys=True).encode()).hexdigest()


def main() -> None:
    ids = lists()
    assert all(len(ids[k]) == v for k, v in SIZES.items()), {k: len(v) for k, v in ids.items()}
    assert not (set(ids["train"]) | set(ids["val"]) | set(ids["held"])) & banned()
    note = draws_note(r27.DRAWS)
    record = {"ids": ids, "sha256": sha(ids, note), "draws": r27.DRAWS, "draws_note": note,
              "source": str(r27.IDS), "excluded": "val_split.json ∪ P2 fit ∪ P2 held"}  # fmt: skip
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: len(v) for k, v in ids.items()}), record["sha256"])


if __name__ == "__main__":
    main()
