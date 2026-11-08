#!/usr/bin/env python3
"""Retain every §56 result and integrity hash; no checkpoint selection."""

import argparse
import json
import statistics
from pathlib import Path

from s36_mps_feasibility import digest
from s37_recipe_isolation import save_json
from s56_verify import verified_json


def summarize(out, destination):
    assert verified_json(out / "status.json")["complete"]
    verification = verified_json(out / "verification.json")
    logs = verified_json(out / "training.json")
    rows = verified_json(out / "rows.json")
    summary = verified_json(out / "summary.json")
    plan = verified_json(out / "pilot_plan.json")
    initial = summary["dev"]["initial"]["mean_psnr"]
    results = {}
    for arm in ("baseline", "describe", "reweight", "both"):
        dev = summary["dev"][arm]
        results[arm] = dict(
            dev,
            delta_vs_initial=dev["mean_psnr"] - initial,
            diagnostic_pass=(
                arm != "baseline"
                and dev["mean_delta"] > 0
                and dev["median_delta"] > 0
                and dev["improved"] >= 5
            ),
            fit=summary["fit"][arm],
            dev_calibration_mse=statistics.mean(
                r["calibration_mse"] for r in rows if r["arm"] == arm and r["split"] == "dev"
            ),
        )
    hashes = {
        p.name: digest(p)
        for p in out.iterdir()
        if p.suffix in (".json", ".pt", ".py") and not p.name.startswith("._")
    }
    report = dict(
        date="2026-11-05",
        source=str(out),
        plan=plan,
        results=results,
        within_both={a: s for a, s in summary["dev"].items() if a.startswith("both_as_")},
        initial_dev_psnr=initial,
        updates=len(logs),
        all_training_solves_converged=all(
            all(v for k, v in r["stats"].items() if k.endswith("_converged")) for r in logs
        ),
        all_evaluation_solves_converged=all(r["stats"]["forward_converged"] for r in rows),
        evaluation_forwards=len(rows),
        frozen_drunet=True,
        verification=verification,
        tests=dict(
            focused="13 passed; 100% statement and branch coverage of new modules",
            attention_parameters="Both pooling modules receive nonzero image gradients",
            full_suite=(
                "672 passed, 6 skipped, 20 deselected; "
                "code-map failure subsequently fixed and rerun"
            ),
            repository_coverage="87.98%; repository-wide 100% gate remains unmet in other modules",
            lint=(
                "New files pass; repository-wide 35 existing errors "
                "and 3 existing formatting failures"
            ),
            build="wheel and sdist built successfully",
        ),
        real_evaluation=(
            "Not run for these new endpoints; "
            "no real-image superiority or zero-shot calibration claim."
        ),
        decision=(
            "No automatic promotion. A 64-update development pilot "
            "is not convergence or benchmark evidence."
        ),
        artefact_sha256=hashes,
    )
    save_json(destination, report)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("reports/s56-dual-pma.json"))
    args = parser.parse_args()
    summarize(args.out, args.report)


if __name__ == "__main__":
    main()
