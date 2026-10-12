#!/usr/bin/env python3
"""Protocol 018 Amendment 3: the smoke's definition of done, checked before the pilot launches.

Reads the smoke's report.json (u018_pilot.py --samples 200 --dev-limit 8) and exits 1 unless
every gate holds; each check is printed as one DOD line. Integrity (repo and data SHA) and the
unit tests are gated in the job before the smoke runs.

  G1 complete      init and end dev passes, criterion, coverage and measured projection present;
                   not stopped
  G2 finite        every dev PSNR finite
  G3 dev parity    each dev case's blind sigma equals S0(a)'s noisy_sigma (rel. 1e-4): the dev
                   synthesis is S0(a)'s
  G1b clip range   the training [lo, hi] context range is recorded and finite
  G2b train loss   per-step losses finite; second-half mean <= 1.5 x first-half mean (a
                   blow-up detector: 25 noisy steps under warm-up)
  G4 CG 300 check  the untrained model at CG 300 reproduces S0(a)'s DPIR floor3 CG 300 within
                   0.1 dB (mean over the --cg-check cases). init (CG 10) - S0(a) is reported
                   as a finding: the smoke at b820146 found CG 10 +0.63 dB above CG 300, and
                   early-stopped CG regularising was the leading explanation
  G5 context       training a, b fallback share <= 0.10 (the 68 % crop fallback is gone)
  G5b parity       each dev context feature median lies inside the training [lo, hi]
  G6 cost          the measured full-scale projection <= CAP units (argv 2, default 12)

    python examples/u018_smoke_dod.py SMOKE_DIR [CAP]
"""

import json
import math
import sys
from pathlib import Path

report = json.loads((Path(sys.argv[1]) / "report.json").read_text())
CAP = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0  # units the user approved
evals = {e["label"]: e for e in report.get("evals", [])}
cov, proj = report.get("coverage", {}), report.get("projection_measured", {})
s0a = {
    r["id"]: r
    for r in map(json.loads, Path("reports/s0a-matched-gap.rows.jsonl").read_text().splitlines())
}
init = evals.get("init", {}).get("rows", [])
paired = [(r, s0a[r["id"]]) for r in init if s0a.get(r["id"], {}).get("noisy_dpirfloor3_psnr")]
level = [r["psnr"] - s["noisy_dpirfloor3_psnr"] for r, s in paired]
lo, hi = cov.get("lo"), cov.get("hi")
cg300 = [
    r["psnr"] - s0a[r["id"]]["noisy_dpirfloor3_psnr"]
    for r in report.get("cg300_check", [])
    if s0a.get(r["id"], {}).get("noisy_dpirfloor3_psnr")
]
losses = report.get("step_losses", [])
half = len(losses) // 2
dev_median = (
    [sorted(r["context"][k] for r in init)[len(init) // 2] for k in range(3)] if init else None
)
checks = {
    "G1_complete": {"init", "end"} <= evals.keys()
    and "criterion" in report
    and "full_scale_units" in proj
    and "stopped" not in report,
    "G2_finite": all(math.isfinite(r["psnr"]) for e in evals.values() for r in e["rows"]),
    "G3_dev_parity": bool(paired)
    and all(abs(r["sigma"] / s["noisy_sigma"] - 1) <= 1e-4 for r, s in paired),
    "G1b_clip_range": bool(lo and hi) and all(map(math.isfinite, lo + hi)),
    "G2b_train_loss": half > 0
    and all(map(math.isfinite, losses))
    and sum(losses[half:]) / (len(losses) - half) <= 1.5 * sum(losses[:half]) / half,
    "G4_cg300_check": bool(cg300) and abs(sum(cg300) / len(cg300)) <= 0.1,
    "G5_context": cov.get("n", 0) > 0 and cov["fallbacks"] / cov["n"] <= 0.10,
    "G5b_context_parity": bool(dev_median and lo and hi)
    and all(a <= m <= b for a, m, b in zip(lo, dev_median, hi, strict=True)),
    "G6_cost": proj.get("full_scale_units", math.inf) <= CAP,
}
info = {
    "pairs": len(paired),
    "init_minus_s0a": sum(level) / len(level) if level else None,
    "cg300_minus_s0a_per_case": cg300,
    "init_minus_s0a_per_case": {r["id"]: d for (r, _), d in zip(paired, level, strict=True)},
    "context_train_median": cov.get("context_median"),
    "context_dev_median": dev_median,
    "context_train_lo_hi": [lo, hi],
    "context_dev_lo_hi": [
        [min(r["context"][k] for r in init) for k in range(3)],
        [max(r["context"][k] for r in init) for k in range(3)],
    ]
    if init
    else None,
    "loss_halves": [sum(losses[:half]) / half, sum(losses[half:]) / (len(losses) - half)]
    if half
    else None,
    "fallback_share": cov["fallbacks"] / cov["n"] if cov.get("n") else None,
    "dev_fallback_share": sum(r["fallback"] for r in init) / len(init) if init else None,
    "projection": proj,
    "dev_timing": {k: v for k, v in evals.get("init", {}).items() if k != "rows"},
    "data_seconds_mean": cov.get("data_seconds_mean"),
}
for name, ok in checks.items():
    print("DOD", name, "PASS" if ok else "FAIL", flush=True)
print("DOD_INFO", json.dumps(info), flush=True)
sys.exit(0 if all(checks.values()) else 1)
