#!/usr/bin/env python3
"""019 §32 task-level run: the fixed val monitor subset (auditor): one val frame from each of 96
seeded val gyro groups (of 137), plus the 6 val frames with the largest light fraction (the light
survey, val side), so the val curve, the light strata and the image triplets cover the risk.

    python examples/s32_val_monitor.py SURVEY_DIR   # writes reports/s32/val_monitor.json
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

OUT = Path("reports/s32/val_monitor.json")
GROUPS, LIGHT, SEED = 96, 6, 0


def main():
    survey = Path(sys.argv[1])
    val = json.loads(Path("reports/s32/val_split.json").read_text())["val_ids"]
    starts, _ = stream(ROOT)
    groups: dict[int, list[int]] = {}
    for case in sorted(val):
        groups.setdefault(int(starts[case - 1]), []).append(case)
    rng = random.Random(f"s32-val-monitor-{SEED}")
    picked = sorted(rng.choice(groups[g]) for g in rng.sample(sorted(groups), GROUPS))
    rows = [
        json.loads(x)
        for p in sorted(survey.glob("val_*.jsonl"))
        for x in p.read_text().splitlines()
    ]
    assert {r["case"] for r in rows} == set(val), "the light survey must cover every val frame"
    light = [r["case"] for r in sorted(rows, key=lambda r: (-r["light_frac"], r["case"]))
             if r["case"] not in picked][:LIGHT]  # fmt: skip
    ids = picked + sorted(light)
    record = {"ids": ids, "light_heavy": sorted(light), "groups": len(groups), "seed": SEED,
              "rule": f"one frame from each of {GROUPS} seeded val gyro groups + the {LIGHT} val "
                      "frames with the largest light fraction (light survey)",
              "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}  # fmt: skip
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(len(ids), record["sha256"])


if __name__ == "__main__":
    main()
