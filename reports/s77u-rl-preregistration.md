# §77u pre-registration: Richardson–Lucy post-processing of x_phys (descriptive control, 19 Nov 2026)

Committed before any cited output. A one-crop mechanics smoke ran first (CPU, scratchpad, never cited); its K = 0 reproduced the known §77p x_phys value on case 4923 (input p, 20.85 dB).

**User (19 Nov):** "did we try applying Lucy Richerdson algo as post-processing?" It was never run before; RL appears only as a citation in reports/s77_paper/related.tex.

**Auditor (19 Nov):**
- A descriptive control is OK.
- Fix K now and report K = 0 beside it.
- Not a gallery candidate.
- One MPS job at a time.

**Expectation:** RL inverts the same H′, so it should re-create the gyro echo and ring more as K grows. It never fills the null band (§71). It does add a Poisson likelihood and the saturation mask.

## Method

- **Crops:** the 51 §77o-b crops at 384², inputs 0 (Y, exact H) and p (Y, the §77r eval perturbation H′). The render, mask, blind σ and §77p model are exactly those of the §77t synth eval.
- **Iterations:** K = 10 masked RL iterations from x_phys under the same operator: x ← x · Hᵀ(M y / Hx) / Hᵀ M, clamped at 1e-6. Pixels H′ never reaches stay as x_phys.
- **Reported per input:**
  - mean display PSNR at K = 0 (= x_phys) and at K = 10;
  - the median gyro-echo covariance (§76 statistic, descriptive);
  - RL − x_phys with group-bootstrap CI and wins.
- **No reading rule and no follow-up method choice from this.** R20 is not run unless synthetic RL beats x_phys at p, in which case the auditor is asked first.
- **Clamp policy:** [0, 1] before display PSNR and echo, the same as §77t.

## Cost and outputs

- **Cost:** MPS, after the §77t eval chain, about 30–40 min.
- **Script:** `examples/s77u_rl.py`.
- **Outputs:** SSD `benchmarks/s77u-rl/` (rows.jsonl, claims.json, sha256 sidecars).
