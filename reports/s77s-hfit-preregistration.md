# §77s pre-registration: GDN-referenced gyro-error fit on real frames (diagnostic, 17 Nov 2026)

Committed before any code or fit output. The auditor approved it as a diagnostic (17 Nov) with changes C1–C3 and two limits, all applied below. The user asked for it on 17 Nov, after rejecting distillation for the reasons below. The user's idea was to train on R20 with GDN's outputs as targets. The idea was turned down for three reasons:
- the GDN outputs cap the result at GDN;
- R20 is our only real test set, so training on it leaks;
- it breaks the user's rules (no training on real data, no distillation from GDN).

This test uses GDN's output **only as a measurement reference**: nothing is trained, and no model sees it.

**Question.** Is the real-image deficit vs GDN caused by gyro/H error? And if H were right, how much of the deficit would close?

Prior evidence:
- §77p-D: GDN's output re-blurred by our H leaves an edge-structured residual on real frames: "consistent with H error; not established".
- §34: RecipeNet's y-predicted corrections did not help on R20 (uncorrected preferred 3/3, an OIS-gain effect). The open prerequisite there was "measure real error statistics on GBR cal-10".

## Fit

Per scene, with x̂ = GDN's output (8-bit, decoded as (u/255)^2.2, as in §77p-D):

**θ\*** = argmin_θ ‖M (y − H(θ) x̂)‖², where:
- **θ** has 8 parameters: t_d (gyro sync offset), bias (3), dr (gyro→camera rotation, 3) and log OIS gain.
- **H(θ)** is built from the raw `gyro.txt` through `s34_real.corrected_meta` and then `s58_sampling.geometry`. This is the same path as §70's H, so θ = 0 reproduces it, which is checked.
- **M** = support ∧ ¬light_y (as in §70) ∧ the support of H(θ). The fixed §70 support is used, so that θ cannot shrink M.

**Bounds:** 1.5 × the §26/§31 clip, never informed by R20:
- t_d ±30 ms; bias ±0.03 rad/s per axis; dr ±2.25° per axis; OIS gain [0.2, 1.2].

**Optimiser:** bounded Powell (scipy), derivative-free, with a multi-start over t_d ∈ {−15, 0, +15} ms. The best start is kept.

**Not fitted:** pivot, focal (weakly identifiable, small), and rolling-shutter readout (not representable by MotionBlur; disclosed).

## Sets

1. **Validation of the fit, synthetic (must pass before any real fit is read):** 10 of the 51 §77o-b crops, chosen by a fixed seed.
   - **Exact-H control.** O0: GDN on Y with H exact. The fitted θ should stay near 0, and the residual drop q = 1 − r(θ\*)/r(0) is the overfitting floor, i.e. how much θ absorbs GDN's own error.
   - **Recovery.** The same crops, observed through a known perturbation (the §77r eval draw) with GDN given the perturbed field. The fit must recover t_d within 3 ms and OIS within 0.1 on ≥ 7/10 crops where that term is non-zero. Otherwise the fit is not identifiable, and the real reading is void.
2. **Real R20,** 20 scenes (diagnostic, descriptive; no choice is tuned on it).
3. **Real GBR cal-10,** the 10 calibration scenes: the real error-statistics measurement §34 left open. The fitted θ are descriptive only.

The 69 sealed scenes stay untouched.

## Reported

- Per scene: θ\*; r and ρ at θ = 0 and θ\*; q; and whether any parameter sits at a bound.
- Residual maps before and after the fit, for the 3 highest-ρ R20 scenes (as in §77p-D).
- The θ\* distribution on R20 + cal-10 vs the §26 prior ranges.
- **Edge correlation e** (C2): the Pearson correlation over M between |y − H(θ)x̂| and |∇(H(θ)x̂)|, at θ = 0 and θ\*; Δe = e(0) − e(θ\*).
- **Cross-reference fit** (C1): the same fit on R20 and on the exact-H control, with x̂ = P0b (§77p, blind σ floored at 0.005) in place of GDN, giving θ\*_P0b.

## Reading (fixed now)

- **Points to H error:**
  - the real median q exceeds the 90th percentile of the exact-H control q;
  - θ\* is at a bound on ≤ 5/20 R20 scenes;
  - the real median Δe exceeds the control's 90th-percentile Δe (C2; the maps themselves are descriptive only);
  - θ\*_GDN and θ\*_P0b agree in sign and roughly in magnitude (t_d within 5 ms, OIS within 0.15) on ≥ 12/20 R20 scenes (C1).
    - Why: GDN's own real-image errors (over- or under-sharpening, ringing) can be absorbed by the blur-scale terms. The control uses seen crops, where GDN's x̂ is much better than on real frames, so its floor is too low. If two very different restorers imply the same correction, it is the H, not the reference.
- **Does not point to H error:** the real median q ≤ the control median.
- **Otherwise:** ambiguous.

## Headroom restore (only if the reading is "points to H error")

- **Restores:** §77p P0b (blind σ floored at 0.005, as trained) on R20 with H(θ\*), next to P0b with the §70 H, and GDN cached.
- **Gallery:** a three-way blind gallery in the §77p R20 layout (catch items, sealed key, new seeds "s77s-r20-items" / f"s77s-r20-key-{item}"), rated by the user.
- **This is an oracle-referenced bound, never a method.** H(θ\*) used GDN's output.
- **Reading:**
  - **GDN still best on ≥ 15/20:** the FITTED terms (t_d, bias, dr, OIS) do not explain the deficit (C3). It does not show that the deficit is not H error: pivot, focal and rolling shutter are unfitted, and the fit can fail.
  - **P0b(H\*) best or tied on ≥ 8/20:** H error is the main deficit. The next line is a gyro-correction stage estimated from y and the gyro alone (no GDN), with the θ\* statistics from cal-10 replacing the unmeasured §26 prior.
  - **Otherwise:** inconclusive.

## Limits (auditor)

- **R20 θ\*:** never feeds any later method choice.
- **cal-10 θ\* statistics:** using them in a method (e.g. replacing the §26 prior) derives a prior from GDN outputs, a mild form of using GDN as a teacher, which the user's no-distillation rule covers. That needs the user's explicit OK before any such pre-registration. The diagnostic itself does not.
- **User rating:** a separate sitting with its own key and catch items. The §77r galleries are rated as soon as they're ready and are not held for §77s.

## Cost and order

- **Runs after the §77r evaluation.** It is MPS only, so it runs one job at a time and never in parallel with §77r.
- **Estimated cost:** about 300 Powell evaluations per start, 3 starts, and about 1–2 s per H build plus forward pass at 1000×760. That gives about 15–30 min per scene, about 8–15 h for 30 real scenes plus 20 synthetic fits. A timing smoke on one scene comes first. If the smoke exceeds 1 h per scene, the fit runs at half resolution (disclosed).
- **No GPU units.** User rating: ~15 min (only if the restore runs).

## Outputs

- SSD `benchmarks/s77s-hfit/`: fits.jsonl, maps/, r20/, page/, with sha256 sidecars.
- Script: `examples/s77s_hfit.py`.
