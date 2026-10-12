#!/usr/bin/env python3
"""018 smoke definition of done (docs/u018-smoke-spec.md): exit 1 unless every gate holds.

Reads SMOKE_DIR/report.json. Each gate is printed as a DOD line, and the report-only numbers
as DOD_INFO. --dry-run (the local MPS run, L10) checks wiring only: completeness, finiteness,
dev parity, the mask spot check, persistence and the projection formula, not the value gates.

    python examples/u018_smoke_dod.py SMOKE_DIR [--cap UNITS] [--dry-run]
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from u018_pilot import LEAN_SAMPLES, S0A_ROWS, SAMPLES, full_scale_units  # noqa: E402

SMOKE_INIT = 19.120  # init mean on the 8 smoke cases: smokes at 81e26a0 and 12d60ba (S3b)


def check(report, cap, dry_run):
    evals = {e["label"]: e for e in report.get("evals", [])}
    cov, proj = report.get("coverage", {}), report.get("projection_measured", {})
    s0a = {r["id"]: r for r in map(json.loads, Path(S0A_ROWS).read_text().splitlines())}
    init = evals.get("init", {}).get("rows", [])
    paired = [(r, s0a[r["id"]]) for r in init if s0a.get(r["id"], {}).get("noisy_dpirfloor3_psnr")]
    cg300 = [
        r["psnr"] - s0a[r["id"]]["noisy_dpirfloor3_psnr"]
        for r in report.get("cg300_check", [])
        if s0a.get(r["id"], {}).get("noisy_dpirfloor3_psnr")
    ]
    lo, hi = cov.get("lo"), cov.get("hi")
    losses = report.get("step_losses", [])
    half = len(losses) // 2
    dev_median = (
        [sorted(r["context"][k] for r in init)[len(init) // 2] for k in range(3)] if init else None
    )
    full = (LEAN_SAMPLES, 450) if report.get("lean") else (SAMPLES, 1316)
    formula = (
        full_scale_units(
            proj["seconds_per_sample"],
            proj["per_case"],
            report.get("mask_cache", {}).get("seconds", math.nan),
            *full,
            report.get("units_per_hour", math.nan),
        )
        if {"seconds_per_sample", "per_case"} <= proj.keys()
        else math.nan
    )
    gates = {
        "G1_complete": {"init", "end"} <= evals.keys()
        and "criterion" in report
        and "full_scale_units" in proj
        and "stopped" not in report,
        "G1b_clip_range": bool(lo and hi) and all(map(math.isfinite, lo + hi)),
        "G2_finite": bool(evals)
        and all(math.isfinite(r["psnr"]) for e in evals.values() for r in e["rows"]),
        "G2b_train_loss": half > 0
        and all(map(math.isfinite, losses))
        and sum(losses[half:]) / (len(losses) - half) <= 1.5 * sum(losses[:half]) / half,
        "G3_dev_parity": bool(paired)
        and all(abs(r["sigma"] / s["noisy_sigma"] - 1) <= 1e-4 for r, s in paired),
        "G6_formula": math.isclose(proj.get("full_scale_units", math.nan), formula, rel_tol=1e-9),
        "S8_mask_cache": report.get("mask_cache", {}).get("spot_check") is True,
        "S9_persisted": report.get("persisted") is True,
    }
    if not dry_run:
        init_mean = evals.get("init", {}).get("mean_psnr", math.nan)
        rate, per_case = proj.get("seconds_per_sample", math.nan), proj.get("per_case", math.nan)
        gates |= {
            "S3b_reproduces": len(init) != 8 or abs(init_mean - SMOKE_INIT) <= 0.01,
            "G4_cg300_check": bool(cg300) and abs(sum(cg300) / len(cg300)) <= 0.1,
            "G5_context": cov.get("n", 0) > 0 and cov["fallbacks"] / cov["n"] <= 0.10,
            "G5b_context_parity": bool(dev_median and lo and hi)
            and all(a <= m <= b for a, m, b in zip(lo, dev_median, hi, strict=True)),
            "G6_cost": proj.get("full_scale_units", math.inf) <= cap,
            "S7_rates": 0.18 <= rate <= 0.72 and 9 <= per_case <= 14,
        }
    info = {
        "pairs": len(paired),
        "init_mean": evals.get("init", {}).get("mean_psnr"),
        "cg300_minus_s0a_per_case": cg300,
        "init_minus_s0a_per_case": {
            r["id"]: r["psnr"] - s["noisy_dpirfloor3_psnr"] for r, s in paired
        },
        "first_loss": report.get("first_loss"),
        "first_identity_loss": report.get("first_identity_loss"),
        "context_train_median": cov.get("context_median"),
        "context_dev_median": dev_median,
        "context_train_lo_hi": [lo, hi],
        "fallback_share": cov["fallbacks"] / cov["n"] if cov.get("n") else None,
        "loss_halves": [sum(losses[:half]) / half, sum(losses[half:]) / (len(losses) - half)]
        if half
        else None,
        "projection": proj,
        "units_per_hour": report.get("units_per_hour"),
        "criterion": report.get("criterion"),
    }
    return gates, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("smoke", type=Path)
    parser.add_argument("--cap", type=float, default=6.0, help="units the user approved")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.smoke / "report.json").read_text())
    gates, info = check(report, args.cap, args.dry_run)
    for name, ok in gates.items():
        print("DOD", name, "PASS" if ok else "FAIL", flush=True)
    print("DOD_INFO", json.dumps(info), flush=True)
    sys.exit(0 if all(gates.values()) else 1)


if __name__ == "__main__":
    main()
