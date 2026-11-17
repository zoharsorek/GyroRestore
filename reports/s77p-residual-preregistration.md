# §77p-D: data-consistency residual of GDN's output under our gyro H (17 Nov 2026)

**Status:** descriptive diagnostic, committed before computing. It makes no claim, is no gate and is no tuning target (auditor, 17 Nov).

**Question.** Is GDN's real-image win compatible with our gyro H? If H is right, re-blurring GDN's sharp estimate with H should reproduce y down to the noise. If H is wrong (sync, OIS, calibration, rolling shutter), the residual should exceed the noise and show edge structure: doubled edges along the blur.

## Statistic

For each frame, with x̂ = GDN's output and M = support ∧ ¬light_y:
- r = ‖M(y − H x̂)‖ / ‖M y‖;
- ρ = ‖M(y − H x̂)‖ / (σ̂ √|M|), the residual RMS over the blind σ̂ (current8's blind σ, floored at 0.005). This normalises for noise level.

x̂ is GDN's 8-bit display-encoded output, decoded as (u/255)^2.2. The synthetic x̂ goes through the identical encode/decode, so quantisation affects both sets equally.

## Sets

- **Real:** R20, 20 scenes. y, poses/masses and data_support come from §70 `inputs.pt`; x̂ = §70 `gdn_cached.png`.
- **Synthetic floor (H exact by construction):** the 51 §77o-b crops at 384². Our H is from the same exact gyro. GDN is re-run as in §77o-b (repro max |Δ| reported).
  - (i) **O0:** y = Y, GDN's dataset render (avg_blur with saturation, objects, colour round trip and PG noise);
  - (ii) **O2f:** y = y2f (H x inside the support, so consistent), GDN on y2f.

## Reading (one line, fixed now)

- **Points to H error:** the real median ρ exceeds the synthetic O0 90th percentile, AND the saved residual maps of the 3 scenes with the highest ρ show edge doubling along the blur direction.
- **Does not point to H error:** the real median ρ is within the O0 inter-quartile range.
- **Otherwise:** ambiguous.

Either way, real noise/ISP, real saturation and the learned-prior domain gap are not separated by this test.

## Outputs

- SSD `benchmarks/s77p-residual/`: rows.jsonl (per frame r, ρ, σ̂ and |M|), summary.json, and residual maps (|y − H x̂| ×8, display gamma) for the 3 highest-ρ real scenes and 3 synthetic crops, with sha256 sidecars.
- Script: `examples/s77p_residual.py`. CPU/MPS, minutes.

## Deviation D1 (17 Nov, after the first run)

The first run took the real σ̂ from §70's `inputs.pt`. That value is floored at 7.65/255 = 0.03 on all 20 scenes, not the preregistered blind σ floored at 0.005, so real ρ was not comparable with the synthetic sets.
- **Seen in that run:** real median ρ 0.65 against an O0 inter-quartile range of 1.25–1.79 ("ambiguous"). The r statistic does not depend on σ: real median 0.064, O0 0.178.
- **Fix:** the script now computes the real σ̂ as preregistered, and the run is repeated. Only the corrected run is read.
