# §77p R20: blind three-way of the learned prior on real images (16 Nov 2026)

This file is committed before any R20 output. The auditor approved the design on 16 Nov, with conditions 1–5 (all applied). It goes into docs/019 as §77p-R20.

**Why.** §77p came out BETWEEN on synthetic data: the learned prior P0 is indistinguishable from GDN on the dataset input after the seen-crop correction (+0.07 [−0.68, +0.87]). It is +2.6 dB over current8.

On real R20 (§73 G2), GDN was preferred over current8 on 17 of 19 scenes, with least ghosting on 18 of 20. The user's stopping question is whether the pipeline can overcome the real distortion the gyro does not measure. This test asks whether P0 moves from current8 toward GDN on real images.

## Arms

- **P0:** the §77p checkpoint best-step=001400 (sha256 92ecf3d3…), CG 20 as trained. It runs on §70's saved inputs: y, gyro poses/masses, data_support = support ∧ ¬light_y, and σ, exactly as §70 current8 used them. There is no tuning on R20.
- **current8:** §70 `eight_tight.png`, cached.
- **GDN:** §70 `gdn_cached.png`, cached.

**Gate before any P0 output.** The untrained model with converged CG (1500, 1e-6) must reproduce §70 `eight_tight.png` on scene 002 within mean |Δ| ≤ 1/255. Otherwise the run stops.

## Gallery (`examples/s77p_r20.py gallery`)

- **Items:** the 20 R20 scenes plus 4 catch items. A catch item shows one arm in all three panels (§74a-style).
- **Order:**
  - item order seeded with rng "s77p-r20-items", labelled I01–I24;
  - panel order per item seeded with f"s77p-r20-key-{item}".
- **Layout** (§73 G2):
  - the blurry input, then A/B/C;
  - the full frame at ½, plus the §73 zooms (§70 max_grad_b6; ringing_regions for 002/053/089; highlight_y for 014/027) at 2×.
- **Key:** on the SSD at `benchmarks/s77p-r20/blind_key.json`. Its sha256 is committed before the page is shown. The key is opened only after the user's answers are committed verbatim.
- **Rater:** the user. They answer per item `best=A|B|C|-` and `ghost=A|B|C|-` (least ghosting; "-" means no preference).
- No NR metrics are computed or shown before the answers. NR metrics never gate anything.

## Reading (fixed now)

Counts are over the 20 real items. A "-" (no preference) is counted separately.

- **Stopping evidence:** GDN is chosen best on ≥ 15 of 20. The real distortion then lies beyond what the learned prior and the gyro H fix at this scale, and §77q (learned repair) would be synthetic-only.
- **Progress:** P0 is chosen best, or "-" with P0 among the tied, on ≥ 8 of 20. §77q and the GPU go-path are then justified, with the quote going to the user.
- **Otherwise:** inconclusive, reported descriptively.

**Also reported:**
- counts per arm for both questions;
- P0 vs GDN and P0 vs current8 pairwise preference, with two-sided sign-test p, for comparison with §73 G2 (GDN 17/19, 18/20);
- per-scene P0 unconverged solves (CG 20 is truncated by design);
- mean |Δ| of P0 vs current8 and vs GDN.

**Catch items:** the expected answer is "-". If 2 or more of the 4 get a non-"-" answer, the rater-consistency flag is raised in the readout. It does not invalidate the result.

## Caveats

- R20 is dev, n = 20, single checkpoint and seed, pilot scale.
- §73 compared current8 with GDN in a different gallery; current8 here is the same cached image.
- The user has seen §77p's synthetic readout, which could prime them toward P0. The blind per-item order protects each choice.

## Cost

- Gate: one converged init run at 1000×760, ~5–10 min on MPS.
- P0 at CG 20: ~1 min per scene, so ~20 min in all.
- Local only, no GPU units.
- The user's rating time: 24 items, ~20 min.

## Amendment R1 (auditor, 16 Nov; before any page is shown)

1. The least-ghosting question (§73 G2's second question, the §73 failure mode) is reported descriptively next to "best": counts per arm, and P0 vs GDN with a sign-test p.
2. P0 and current8 use the identical real-gyro H, data_support and σ from §70's `inputs.pt`, so the contrast is the prior (and solver budget) only. If any frame needed a different setting for P0, that frame would be excluded and counted, not adapted. The script has no per-frame setting; a frame that fails to restore is excluded and counted.

## Gallery sealed (16 Nov, before showing)

- All 20 scenes restored, none excluded. P0 had 6–7 of 8 solves unconverged per scene (CG 20, truncated by design), at 15–35 s per scene.
- Mean |Δ| of P0 vs current8 is 3.3–12.6/255; vs GDN it is 4.0–15.6/255.
- Key: `benchmarks/s77p-r20/blind_key.json`, **sha256 9a301d8b3428e0c66e7a16c27f8e4a99666e793de676c12455e5949412d32799**. Strips are in `benchmarks/s77p-r20/page/strips` (24 items, I01–I24).

## Result (17 Nov; answers dadd963 committed before unblinding; key sha256 matches 9a301d8b…)

**Reading:** STOPPING EVIDENCE under the preregistered rule (GDN best on ≥ 15 of 20).

- **Best overall** (20 real scenes): GDN 19, P0 0, current8 0. One scene (035) has no answer ("?").
- **Least ghosting:** GDN 19, P0 0, current8 0. 035 is "-" (no preference).
- 035 is also the scene where §73 G2's user chose current8.
- **Sign tests:** P0 vs GDN is 0:19 on both questions, p ≈ 3.8e-6.
- **Progress count:** P0 best, or "-" with P0 among the panels, on 1 of 20 (035) vs the ≥ 8 threshold.
- **P0 vs current8:** never chosen against each other, so it is not identified by the answers.
- **Catch items:** all 4 answered best "?" (a non-answer) and ghost "-". Counting only definite A/B/C picks on catch items (auditor ruling): 0, so no flag.
- **vs §73 G2:** GDN 17/19 best and 18/20 least ghosting there, against 19/20 on both here. The learned prior did not move the real-image preference.

**Visual note** (descriptive, after unblinding):
- On 094 (I11), P0 keeps current8's repeated-edge ghost rings, slightly softer. GDN is clean.
- On 068 (I06), P0 is close to GDN.
- On 002 (I01), P0 has fewer ghost rings than current8, but some remain where GDN has none.
- Edge replicas at a consistent offset are the signature of an H error (the restored kernel does not match the real blur), not of noise or of the prior.

**Conclusion (auditor wording):**
- By the preregistered reading, this is stopping evidence for the learned-prior extension at pilot scale. The user preferred GDN on 19 of 20 scenes (best and least ghosting); P0 got 0 of 20.
- The remaining real-image deficit lies outside what the learned prior and synthetic noise training address.
- This test does not separate H error (sync, OIS, calibration, rolling shutter) from real noise/ISP, real saturation and objects, or a domain gap in the learned prior.
- §77q (learned repair on synthetic y ≠ Hx) is synthetic-only and not justified.
- Whether the line stops is the user's decision under their own condition. The cumulative real-image record is:
  - §73 G2: the classical chain was best on 2 of 19;
  - §73 B2 (robust data term): 0;
  - §77p: 0 of 20 despite closing the synthetic gap;
  - the user's remark below.

**Caveats:**
- R20 is dev, n = 20, with one rater.
- Single checkpoint, pilot scale.
- The user saw §77p's synthetic readout before rating, which would prime toward P0. The result went the other way.

**User remark after unblinding (17 Nov), verbatim:** "I must say though that some of the results were better than once was". This is descriptive and outside the preregistered reading. It matches the visual note: P0 has fewer ghost rings than current8 on some scenes. The three-way answers do not identify P0 vs current8 (neither was ever chosen). A two-way blind P0 vs current8 (§74a style, with catch pairs) would quantify it if wanted. It does not change the stopping reading vs GDN.

## Deviation flagged by the auditor (17 Nov, after unblinding)

Auditor condition 3 says "settings fixed as trained". P0 ran on R20 at §70's σ (the 7.65/255 = 0.03 floor on all 20 scenes), but it was trained with blind σ floored at 0.005. Its schedule input was therefore out of distribution. The 0/20 is extreme, so this likely does not change the reading, but it weakens "the learned prior was tested on real images".

The stopping-evidence label stays, with this caveat. The σ = 0.03 result stays recorded as is. A P0 arm at blind σ, as trained, goes into the next rating session (§77r).
