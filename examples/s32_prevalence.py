"""019 §32 timing fix, outlier prevalence (auditor, after 8f77f3e; ids and rule committed before any
run). 100 FRESH S-train frames, one per seeded clean train gyro group: groups containing none of the
val split, the predictor-init fit set, the dev150 monitor subset, the s32-dev frames or the timing
acceptance set (reports/s32/timing_acceptance_ids.json). Draw 0, FramePatches' seeded window.

Per frame, as s32_timing_acceptance.patch at δ = 0 only (fixed operator, true correction, y_clean
without the saturation term, object footprint excluded): rms(y_clean − H′ x_gt)/σ_n.
Report the share > 0.5 σ_n and > 1.0 σ_n.
RULE: share > 1.0 σ_n above 10 % → a cause check gates the full run; else log it and proceed.

    .venv/bin/python examples/s32_prevalence.py ids   # → reports/s32/prevalence_ids.json
    .venv/bin/python examples/s32_prevalence.py run --out DIR [--part i/n]
    .venv/bin/python examples/s32_prevalence.py summary --out DIR
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s32_timing_acceptance as acc  # noqa: E402
from s32_landscape import DEV  # noqa: E402
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.training.datasets.frames import frame_paths  # noqa: E402

IDS = Path("reports/s32/prevalence_ids.json")
N, SEED = 100, "s32-outlier-prevalence"
LIMIT = 0.10  # share above 1.0 σ_n that gates the full run


def ids() -> None:
    starts, _ = stream(ROOT)
    val = set(json.loads(Path("reports/s32/val_split.json").read_text())["val_ids"])
    fit = set(json.loads(Path("reports/s30/fit_uniform.json").read_text())["ids"])
    dev150 = json.loads(Path("reports/u018-subset150.json").read_text())
    dev150 = set(dev150["ids"] if isinstance(dev150, dict) else dev150)
    paths = [p for split in ("train", "val") for p in frame_paths(str(DEV / "frames"), split)]
    dev = {int(torch.load(p, weights_only=False, mmap=True)[0]["case"]) for p in paths}
    accepted = set(json.loads(acc.IDS.read_text())["fresh"])
    used = val | fit | dev150 | dev | accepted
    groups: dict[int, list[int]] = {}
    for case in range(1, len(starts) + 1):
        groups.setdefault(int(starts[case - 1]), []).append(case)
    have = {int(f.stem) for f in (ROOT / "train/sharp").glob("[0-9]*.png")}  # local 5,500 subset
    clean = sorted(g for g, cases in groups.items() if not used & set(cases) and have & set(cases))
    rng = random.Random(SEED)
    fresh = sorted(rng.choice(sorted(have & set(groups[g]))) for g in rng.sample(clean, N))
    record = {"fresh": fresh, "groups_clean": len(clean),
              "rule": __doc__.split("RULE: ")[1].split("\n")[0],
              "sha256": hashlib.sha256(json.dumps(fresh).encode()).hexdigest()}  # fmt: skip
    IDS.write_text(json.dumps(record, indent=1) + "\n")
    print(len(fresh), len(clean), record["sha256"])


def run(out: Path, part: str) -> None:
    acc.GRID, acc.DENSE = (0.0,), 1  # δ = 0 only; no density pass (acceptance already measured it)
    i, n = map(int, part.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    rows = []
    for case in json.loads(IDS.read_text())["fresh"][i::n]:
        row = acc.patch(case, None, starts, st, mats)
        rows.append({k: row[k] for k in ("case", "box", "sigma_n", "count", "rms_at_0")})
        print(json.dumps(rows[-1]), flush=True)
        (out / f"part_{i}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("PART_DONE", flush=True)


def summary(out: Path) -> None:
    rows = [r for p in sorted(out.glob("part_*.json")) for r in json.loads(p.read_text())]
    rms = np.array([r["rms_at_0"] for r in rows])
    above = float(np.mean(rms > 1.0))
    record = {"frames": len(rows), "ids_sha256": json.loads(IDS.read_text())["sha256"],
              "median_rms_at_0": float(np.median(rms)),
              "share_above_0.5": float(np.mean(rms > 0.5)),
              "share_above_1.0": above, "gates_full_run": above > LIMIT,
              "above_1.0": sorted(r["case"] for r in rows if r["rms_at_0"] > 1.0)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ids":
        ids()
    else:
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        if mode == "run":
            run(out, sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1")
        else:
            summary(out)
