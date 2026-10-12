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
  G4 S0(a) level   |init - S0(a) DPIR floor3 CG 300| <= 1 dB, mean over the paired cases
  G5 context       training a, b fallback share <= 0.10 (the 68 % crop fallback is gone)
  G6 cost          the measured full-scale projection <= 12 units

    python examples/u018_smoke_dod.py SMOKE_DIR
"""

import json
import math
import sys
from pathlib import Path

report = json.loads((Path(sys.argv[1]) / "report.json").read_text())
evals = {e["label"]: e for e in report.get("evals", [])}
cov, proj = report.get("coverage", {}), report.get("projection_measured", {})
s0a = {
    r["id"]: r
    for r in map(json.loads, Path("reports/s0a-matched-gap.rows.jsonl").read_text().splitlines())
}
init = evals.get("init", {}).get("rows", [])
paired = [(r, s0a[r["id"]]) for r in init if s0a.get(r["id"], {}).get("noisy_dpirfloor3_psnr")]
level = [r["psnr"] - s["noisy_dpirfloor3_psnr"] for r, s in paired]
checks = {
    "G1_complete": {"init", "end"} <= evals.keys()
    and "criterion" in report
    and "full_scale_units" in proj
    and "stopped" not in report,
    "G2_finite": all(math.isfinite(r["psnr"]) for e in evals.values() for r in e["rows"]),
    "G3_dev_parity": bool(paired)
    and all(abs(r["sigma"] / s["noisy_sigma"] - 1) <= 1e-4 for r, s in paired),
    "G4_s0a_level": bool(level) and abs(sum(level) / len(level)) <= 1.0,
    "G5_context": cov.get("n", 0) > 0 and cov["fallbacks"] / cov["n"] <= 0.10,
    "G6_cost": proj.get("full_scale_units", math.inf) <= 12.0,
}
info = {
    "pairs": len(paired),
    "init_minus_s0a": sum(level) / len(level) if level else None,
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
