#!/usr/bin/env python3
"""Summarize fixed §54 endpoints and learning curves without checkpoint selection."""

import argparse
import json
import statistics
from pathlib import Path

from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json


def paired(candidate, reference):
    """Require an exact paired case set; never silently score partial evaluation."""
    a, b = ({r["case"]: r for r in group} for group in (candidate, reference))
    assert len(a) == len(candidate) and len(b) == len(reference) and a.keys() == b.keys()
    delta = [a[c]["psnr"] - b[c]["psnr"] for c in a]
    return dict(
        mean_delta=statistics.mean(delta),
        median_delta=statistics.median(delta),
        improved=sum(d > 0 for d in delta),
        n=len(delta),
        mean_l1_delta=statistics.mean(a[c]["l1"] - b[c]["l1"] for c in a),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/s54-staged-chain")
    args = parser.parse_args()
    out = args.out
    status = json.loads((out / "status.json").read_text())
    assert status["complete"] and not status["smoke"]
    motion = json.loads((out / "motion_probes.json").read_text())
    post = json.loads((out / "post_probes.json").read_text())
    ablations = json.loads((out / "ablations.json").read_text())
    endpoint = max(r["step"] for r in post)
    summary = dict(
        status=status,
        artifacts=str(out),
        motion_curves={},
        post_curves={},
        endpoint={},
        real_calibration={},
        promoted=False,
    )
    for split in ("fit", "development"):
        baseline = [r for r in motion if r["stage"] == "published" and r["split"] == split]
        for stage, step in sorted({(r["stage"], r["step"]) for r in motion}):
            group = [
                r
                for r in motion
                if r["stage"] == stage and r["step"] == step and r["split"] == split
            ]
            summary["motion_curves"][f"{split}/{stage}/{step}"] = paired(group, baseline) | {
                k: statistics.mean(r[k] for r in group) for k in ("cal", "field_mae")
            }
        for arm in ("full", "post_only"):
            for step in sorted({r["step"] for r in post}):
                group = [
                    r
                    for r in post
                    if r["arm"] == arm
                    and r["step"] == step
                    and r["split"] == split
                    and r["stage"] == "final"
                ]
                summary["post_curves"][f"{split}/{arm}/{step}"] = paired(group, baseline)
        final = {
            arm: [
                r
                for r in post
                if r["arm"] == arm
                and r["step"] == endpoint
                and r["split"] == split
                and r["stage"] == "final"
            ]
            for arm in ("full", "post_only")
        }
        summary["endpoint"][f"{split}/full_vs_published"] = paired(final["full"], baseline)
        summary["endpoint"][f"{split}/full_vs_post_only"] = paired(
            final["full"], final["post_only"]
        )
        for stage in ("restored", "blended"):
            group = [
                r
                for r in post
                if r["arm"] == "full"
                and r["step"] == endpoint
                and r["split"] == split
                and r["stage"] == stage
            ]
            summary["endpoint"][f"{split}/final_vs_{stage}"] = paired(final["full"], group)
        if split == "development":
            summary["ablations"] = {
                arm: paired([r for r in ablations if r["arm"] == arm], final["full"])
                for arm in ("recipe_off", "pma_off")
            }
    gates = [
        v
        for k, v in summary["endpoint"].items()
        if k in ("development/full_vs_published", "development/full_vs_post_only")
    ]
    summary["development_gate"] = all(
        g["n"] == 8 and g["mean_delta"] > 0 and g["median_delta"] > 0 and g["improved"] >= 5
        for g in gates
    )
    for arm in ("full", "post_only"):
        rows = json.loads((out / f"{arm}_real.json").read_text())
        summary["real_calibration"][arm] = {
            k: statistics.mean(r[k] for r in rows) for k in ("niqe", "topiq")
        }
    baseline_path = Path("reports/s52-unified-native.json")
    assert digest(baseline_path) == baseline_path.with_suffix(".json.sha256").read_text().split()[0]
    baseline = json.loads(baseline_path.read_text())
    summary["real_calibration"]["published"] = baseline["real_calibration10"]["published"]
    summary["published_real_source_sha256"] = digest(baseline_path)
    for name in ("standalone_inference_check", "artifact_integrity"):
        path = out / f"{name}.json"
        if path.exists():
            summary[name] = json.loads(path.read_text())
    summary["limits"] = (
        "Repeated development8 and descriptive calibration10; no SOTA claim, "
        "no convergence claim, no sealed benchmarking or promotion."
    )
    save_json(out / "summary.json", summary)
    save_json(Path("reports/s54-staged-chain.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
