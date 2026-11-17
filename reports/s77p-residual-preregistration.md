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

## Result (17 Nov, corrected run; descriptive)

**Reading:** consistent with H error (doubled edges on 094/089, oriented residual on 005); not established (auditor wording). The mechanical rule says "points to H error". The two statistics disagree:
- σ-normalised ρ: real median 3.04 vs O0 1.38;
- σ-free r: real median 0.064 vs O0 0.178.

Neither is clean. Synthetic O0 is noise-dominated (σ ≈ 0.035), while the real σ̂ sits at the 0.005 floor. A cleaner descriptive statistic, the residual's correlation with the blur-direction gradient of H x̂, is optional for §77r's readout.
- Real median ρ is 3.04 (inter-quartile range 2.42–5.58) vs synthetic O0 at 1.38 (inter-quartile range 1.25–1.79, 90th percentile 2.25); O2f median is 1.22.
- GDN reproduction: maximum |Δ| = 0.0.
- The residual maps of the top-ρ real scenes (094 8.5, 089 8.1, 005 6.2) are edge-structured. 094 and 089 show doubled letter edges; 005 shows oriented edge residual over the whole car and trees. The synthetic O0 maps are noise-dominated, with residual only near saturated regions.

**Caveats, which keep this from being established:**
1. The real blind σ̂ sits at the 0.005 floor (median 0.0051), likely because the phone ISP denoises. This inflates real ρ. The σ-free r goes the other way (real median 0.064 vs O0 0.178, whose heavy PG noise dominates).
2. GDN's x̂ is not ground truth: an imperfect GDN output also leaves edge residual.
3. 089 and 094 are backlit signage, where near-threshold highlights and the ISP tone curve confound the residual.
4. The map file real_028.png is stale, from the first (deviated) run.

**Training-recipe note:** GDN's recipe trains with inaccurate gyro (acc → inacc). §77p trained on the exact H only. So the learned modules have not yet been trained to tolerate H error.
