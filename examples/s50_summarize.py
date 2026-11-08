"""Summarize completed §50 matched comparisons without selecting checkpoints."""

import argparse
import json
import statistics
from pathlib import Path

from s37_recipe_isolation import save_json


def summarize(path):
    rows = json.loads((path / "synthetic_rows.json").read_text())
    real = json.loads((path / "real_rows.json").read_text())
    result = {"run": str(path), "synthetic": {}, "real_descriptive": {}}
    for split in ("fit", "development"):
        by_arm = {}
        for r in rows:
            if r["split"] == split:
                by_arm.setdefault(r["arm"], {})[r["case"]] = r
        summary = {}
        for arm, cases in by_arm.items():
            entry = {
                "mean_psnr": statistics.mean(r["psnr"] for r in cases.values()),
                "mean_field_mae": statistics.mean(r["field_mae"] for r in cases.values()),
            }
            for ref in ("published", "backbone", "frozen"):
                if ref not in by_arm or ref == arm:
                    continue
                assert cases.keys() == by_arm[ref].keys()
                delta = [r["psnr"] - by_arm[ref][c]["psnr"] for c, r in cases.items()]
                entry["vs_" + ref] = {
                    "mean_db": statistics.mean(delta),
                    "median_db": statistics.median(delta),
                    "improved": sum(d > 0 for d in delta),
                    "n": len(delta),
                    "per_case": dict(zip(cases, delta, strict=True)),
                }
            summary[arm] = entry
        result["synthetic"][split] = summary
    baseline = {r["scene"]: r for r in real if r["arm"] == "published"}
    for arm in sorted({r["arm"] for r in real}):
        subset = [r for r in real if r["arm"] == arm]
        result["real_descriptive"][arm] = {
            k: {
                "mean": statistics.mean(r[k] for r in subset),
                "mean_delta_vs_published": statistics.mean(
                    r[k] - baseline[r["scene"]][k] for r in subset
                ),
            }
            for k in ("niqe", "topiq")
        }
    joint = result["synthetic"]["development"].get("joint", {}).get("vs_backbone")
    result["synthetic_promotion_gate"] = bool(
        joint and joint["mean_db"] > 0 and joint["median_db"] > 0 and joint["improved"] >= 6
    )
    result["limits"] = [
        "Eight reused development frames; not a final benchmark.",
        "Real scenes have no sharp ground truth; NR scores cannot establish real superiority.",
        "No dedicated single-image baseline is evaluated in this experiment.",
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run)
    save_json(args.out, result)
    print(json.dumps(result, indent=2))
