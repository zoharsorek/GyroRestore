# Protocol 015: gyro-anchored correction (session calibration + per-frame translation)

**Status: FROZEN, 10 October 2026 (tag `freeze-015`), after two auditor reviews. No fit has
been run.** Changes after this point require a dated amendment. Protocol 002 Amendments 1 and 2
continue to govern the 002 methods (A1 rotation-only, A2 frozen calibration).

## 1. Question

On real gyro/blur mismatch, does a low-dimensional, zero-shot correction of the gyro
operator improve H and restoration? The correction is fitted from the blurred images under
heavy blur, with the gyro anchoring rotation.

Prior art and the claimed delta are in `docs/PROGRESS.md` §6:
- **Hu et al. CVPR 2016:** single image; online delay and rotation centre; accelerometer
  translation; PDAF depth; hand-crafted prior; light streaks and edges.
- **Park & Levoy CVPR 2014:** multi-shot calibration.
- **Gossard & Weiss 2022:** the general mechanism of fitting operator parameters through an
  unrolled network.

The delta under test:
- gyro only (no accelerometer, no depth sensor);
- heavy blur without streak or edge cues;
- scoring through a learned or pretrained prior;
- a session/frame parameter split, with an identifiability analysis.

## 2. Model

- **H with translation.** H_j = K (R_refᵀ R(t_j) − (t_j − t_mid) w nᵀ) K⁻¹. This is the
  plane-induced homography under constant camera velocity v, with w = v / d.
  - w and n are expressed in the **reference** camera frame. The model is first order: it
    ignores the rotation of the translation direction during the exposure.
  - t_mid is the t_d-shifted exposure midpoint, the same reference as `geometry.py`
    (the query times include the offset).
  - Like `MotionBlur`, H maps **observation** pixels into the reference sharp image.
  - **The sign and mapping direction are fixed by a test, not by prose.** Before any fit, a
    self-check projects 3D points on a plane at depth d with an exact two-view model
    (rotation R, translation (t_j − t_mid)·v):
    - (a) R = I, pure translation: the formula's H reproduces the sampled positions to
      < 1e-6 px. This fixes the sign and the direction.
    - (b) R ≠ I, at the rig's 95th-percentile angular rate and the 15 px w half-width: the
      deviation of the first-order formula from the exact model is below 0.05 px. The value
      is reported.
  - **Primary:** a fronto-parallel plane, n = (0, 0, 1), giving 3 parameters per frame.
  - **Secondary:** a general plane (+2), only if the primary passes G.
- **Session parameters** θ_s = [t_d, b_x, b_y, b_z, δr_x, δr_y, δr_z], on the existing
  `exposure_homographies` nuisance vector.
  - **Session unit (primary):** one video.
  - **Secondary unit:** pooled by capture day.
- **Frame parameters** θ_f = w.
- **Rate sign** is fixed from the documented sensor convention and never fitted
  (`reports/blind-axes.json`).
- **During any fit,** the pose count N and the support mask are frozen at their A2 values.
- **t_d search.** First a coarse 1-D grid on the forward floor, ±20 ms at 1 ms steps; then
  continuous refinement within the best bracket. The grid profile is reported. (Hu 2016
  measured 10–120 ms phone delays; GyroVD's recorded exposure times probably leave a small
  residual, but that is unmeasured.)
- **Unmodelled confound: rolling shutter.** GyroVD-Syn blur is built from real phone frames,
  so rolling shutter is present, and A2 does not model it. Fitted t_d and w can absorb
  rolling-shutter skew. Diagnostic: fitted w and the forward residual against vertical
  image position (row).

## 3. Identifiability analysis (runs before any blind fit)

- **Confounds stated in advance:**
  - Per frame, constant bias b and lateral w give near-identical uniform drift
    (f·b·τ against f·w·τ); they differ only through perspective at the image edges.
  - δr is confounded with the direction of w.
  - t_d needs angular acceleration within the exposure.
- **Measurement** on the identifiability videos (§4a), at the ground-truth sharp image:
  - **Scaled parameters.** Each parameter is divided by a fixed physical scale: t_d per 1 ms,
    b per 0.013 rad/s, δr per 0.5°, and w per the value giving 1 px of edge drift over the
    exposure.
  - J = ∂(H_θ x_gt)/∂θ on the support, evaluated at θ = the A2 calibration with w = 0.
    Fisher information F = JᵀJ / σ².
  - **σ.** The V1 train blur is clean (noise is added on the fly, per the GyroVD README;
    confirmed on the extracted files, §4a). One seeded draw of the release's noise pipeline
    is added, and σ is that draw's noise-only rms (a diagnostic σ, as A4 permits). If the
    train subset is unavailable (fallback), σ is the blind A4 estimate, and this is stated.
  - **Session information marginalises the frame parameters** (Schur complement):
    F_s = F_ss − Σ_f F_sf F_ff⁻¹ F_fs. Pooling F_ss alone would count bias information that w
    absorbs.
  - Reported: eigenvalues and eigenvectors of F_s (scaled), per-frame F_ff, and the
    Cramér–Rao standard deviation of every parameter.
- **Rule (fixed before G):** a whole parameter is held at its A2 value if the **median over
  the identifiability videos** (over frames, for w) of its Cramér–Rao standard deviation
  exceeds half of its prior half-width. Prior half-widths: t_d 20 ms, b 0.05 rad/s, δr 1°,
  w the value giving 15 px of edge drift.
- **Consequences, stated in advance.**
  - If the rule holds w, G tests θ_s only. The translation half of the question is then
    answered "not identifiable" before G.
  - If the rule holds every θ_s parameter, G tests w only. The calibration half is then
    answered "not identifiable".
  - If it holds both, G does not run and the line stops.
- **Bound.** The analysis at x_gt is an **upper bound** on blind identifiability.

## 4. Gate G: oracle upper bound

### 4a. Data (resolves the A2 dependency on V1 train)

002 A2 fits the V1 axis mapping and fixed offset on V1 *train*, which is deferred (236 GB).
Both arms of G use H at that A2 calibration, so A2 must be fitted first.
- **Preferred:** fetch a V1 train subset by streaming the beginning of
  `GyroVD_Syn_train.tar.gz.part-000` and extracting its first 20 complete videos in archive
  order. A gzip tar stream decodes from its start. The A2 calibration and the
  identifiability analysis use these.
  - **Day coverage.** Record each video's capture day. If fewer than 3 days are covered,
    continue streaming until at least 3 days are, capped at 20 GB read. Report the days. One
    day is acceptable for the A2 axis mapping (a device constant) but weak for the
    identifiability analysis.
  - **Replay record:** the byte range of part-000 read, and the SHA-256 of each extracted
    video's file list and files.
  - **Check:** confirm on the extracted files that the train blur is clean (needed for σ).
  - A subset of the official train split is still "the V1 training split" under A2. Archive
    order is result-blind and deterministic.
- **Fallback, if streaming fails** (needs 002 Amendment 2 part 2): the 50 V1 val videos are
  split by video with seed 0: 10 for the A2 calibration, 10 for identifiability, and 20 for G.
  All three sets are disjoint **by video**.

### 4b. Sample

20 V1 val videos × 5 frames. The sampler, with `random.Random(0)`: first draw the 20 videos
from the val datalist; then draw 5 frames per video from that video's official **scored**
IDs (excluding the first and last two frames of each 100-frame sequence; 002 §95, A5), so
G's frames match V1's evaluator population. None of these videos contributes to the A2
calibration or to the identifiability analysis.

**Procedure:**
1. Fit θ_s (per video) and θ_f (per frame) with oracle access to the ground-truth sharp
   image, minimising the forward floor.
2. Restore with DPIR (frozen DRUNet, 8 stages, CG cap 300, blind σ per A4), once with H at the
   A2 calibration and once with H at the oracle-fitted θ. The prior is identical in both.

**Rule (PSNR averaged per video, then paired across the 20 videos):**
- **Pass:** mean gain ≥ 0.30 dB, **and** the one-sided 95 % lower bound > 0 by **both** a
  percentile bootstrap (10,000 draws, seed 0) and a t-interval on the video means.
- **Fail:** the M5/translation line stops. The negative result is reported.

**Also reported:**
- the floor reduction from θ_s alone, θ_f alone, and both;
- the zero-injection V1 floor and DPIR's V1 PSNR at the A2 calibration, so that 0.30 dB has
  a reference.

## 5. Blind fit F (only if G passes; specified in a 015 amendment before the run)

- One primary score is fixed before the run, chosen between:
  - a prior-tied energy (data term + λ‖x − D(x)‖² with the restorer's denoiser D);
  - a held-out reblur (fit on one pixel or channel partition, score on the other).
- Reblur residual alone is not allowed (the Levin et al. 2009 failure).
- **Comparators:**
  - A2 frozen calibration;
  - the oracle θ from G;
  - a classical Hu-2016-style estimator, if reimplementable;
  - Image as an IMU (Chen & Clark, ICCV 2025) as the translation initialiser, subject to its
    code licence.
- **Development:** V1 train/val only.
- **V1 test:** only at Freeze B, as a secondary analysis unless 002 is amended. It is labelled
  within-day (002 Amendment 2, B2); GyroVD-Real is the out-of-session check.

## 6. Exclusions

- No access to the S test or V1 test.
- No ground-truth image in any blind arm.
- Oracle σ is for diagnostics only.
- Failures and non-converged solves are reported, never dropped.

## Amendment 1 — 10 October 2026 (subset day coverage; before any analysis reads it)

The §4a stream (`examples/v1_train_subset.py`, `reports/v1-train-subset.json`) hit the 20 GB
cap after 43 complete videos, all from **one** capture day (0427). §4a did not say what
happens in that case. Recorded before the identifiability analysis or the A2 V1 calibration
reads any of these videos:
- The analysis proceeds with the day covered (0427), and the days are reported.
- One day is acceptable for the A2 axis mapping, which is a device constant.
- The identifiability analysis is labelled **weak (single capture day)**. Its hold rule
  still applies as written.
- The 43 video IDs are excluded from any future training set (002 Amendment 2 part 6b).
- **Correction to a progress message, not to the rule:** while the stream was running, a
  message to the auditor said the archive "is not day-sorted", having seen it start at
  day 0427. All 43 videos are from 0427, so the archive is most likely grouped by day.

## Amendment 2 — 10 October 2026 (implementation, before any G output)

- **Translation sign and form.** The §2 self-check (`tests/test_geometry.py`, commit
  `a7cee37`) fixes the sign: with w = camera velocity / depth in the reference frame, the
  map is H_j = K (I + τ w nᵀ / (1 − τ w_z)) R_rel K⁻¹, τ = t_j − t_mid.
  - This is a **plus** sign. §2's prose wrote a minus, and §2 said the test decides.
  - The implementation uses the exact constant-velocity plane homography, which contains
    §2's first-order form. Check (a) and check (b) both pass at 1e-6 px; (b)'s first-order
    deviation is therefore moot.
- **V1 conventions** (`benchmark.read_gyrodvd_frame`, commit `a1db7bc`), read from the
  GyroDVD release code: portrait frames, intrinsics, camera_from_imu diag(1, −1, −1), and
  linearisation x^2.2. The exposure window is first start to last end, the release's
  centre convention.
- **Oracle fit settings** (`examples/gate_g.py`):
  - the t_d grid at ±20 ms, 1 ms;
  - then Adam for 60 steps, learning rate 0.05, in scaled units, with t_d kept within
    ±1 ms of the grid optimum;
  - the floor is checkpointed per pose so that memory stays flat.
- **Scoring:** outputs are encoded as round(255 · x^(1/2.2)) and scored with
  `benchmark.gyrodvd_metrics`.
- **Smoke mode** (user authorization of 10 October): it uses the frames given, labels its
  placeholders (axis convention from the release, no hold rule yet), and records no PSNR or
  floor value.
- The full mode refuses to run until the A2 V1 calibration and the identifiability outputs
  exist and the user gives the go-ahead.

## Amendment 3 — 14 October 2026 (blind fit F, cheap version; accepted by the auditor with M1–M3, before any code)

**Why:** 019 §7 passed on the 20 V1 calibration frames: the oracle (θ, w) H gives
+1.36 dB [+0.63, +2.13] over A2 with DPIR floor3 (`reports/v1-transfer-ceiling/`). The
auditor asked for a GT-free fit of the same (θ, w) before any RecipeNet training or V1-train
download. It measures how much of the +1.36 is reachable without the sharp frame, and it is
the zero-training baseline RecipeNet must beat. This is §5's blind fit F, run on the §7
frames in place of G's val sample.

**Frames:** the same 20 calibration frames. They are in-sample for A2 (axes and t_d were
chosen on them), so this is a dev gate, not a claim. §7's results on them are already known;
the rules below are fixed before any blind-fit output. No GT image enters the fit.

**Parameters:** as the §7 oracle: θ = (t_d, b, δr), 7 values, and w, 3 values, per frame,
started at A2 (t_d = +5 ms, the rest 0). Pose count and support are frozen at A2 (§2).
Scaled units and step sizes are as in `v1_residual_attribution.fit`.

**Primary score (§5 choice): held-out reblur.** A prior-tied energy needs a free λ, and
reblur alone is excluded (Levin et al. 2009).
- **Partition:** a fixed checkerboard of 64 × 64 px blocks over the frame, intersected with
  the A2 support: P1 = even blocks, P2 = odd blocks. It is fixed before any output.
- **Alternation, K = 2 rounds** (fixed). Each round:
  1. restore x̂ under the current H, with the data term on P1 only (the mask is P1 ∩ support);
  2. with x̂ fixed, fit (θ, w) by Adam (60 steps, lr 0.05, the attribution fit) to minimise
     the reblur residual ‖M_P2 (H(θ, w) x̂ − y)‖² / |P2|, on held-out pixels only.
- The inner restorer is the 018 model at its untrained setting (frozen DRUNet, 8 iterations,
  CG 10, floor3). On frame 0 it matched DPIR floor3 CG 300 (31.297 vs 31.297), and it is
  about 3× cheaper. This is fixed.
- **Collapse guard:** H stays anchored to the gyro (offsets only, the t_d grid bound ±20 ms
  as in §2), so the identity-H solution of Levin's failure is out of reach. The final
  held-out residual is reported against A2's. If it ends above A2's, the frame keeps A2 (Δ
  = 0) in a guarded reading, as in §7.

**Final scoring:** DPIR floor3 (frozen DRUNet, restore_pnp, CG cap 300) with the blind H and
the FULL support, against the same restorer with A2 H on the same frames in the same job,
using the V1 official evaluator. The frame-0 gate is as in 018 A8 (the A2 arm reproduces
31.2968 within 0.05 dB).

**Reading** (Δ = blind − A2, paired by frame, bootstrap 95 % CI with 10,000 resamples,
`default_rng(0)`, share improved):
- **RECOVERS:** Δ ≥ +0.3 dB and CI low > 0. Then RecipeNet must beat this fit (speed or
  accuracy) to be worth training.
- **HURTS:** Δ ≤ −0.3 dB and CI high < 0.
- **NONE:** otherwise. Then a GT-free fit cannot reach the ceiling here, and RecipeNet must
  learn what a fit cannot.
- **Descriptive:** the share of the oracle gain recovered, Δ_blind / Δ_oracle (reported only
  if the oracle CI excludes 0, which it does); per-frame parameter distance to the §7 oracle
  fit; the held-out residual at A2 vs blind; per-frame Δ against §7's ceiling Δ.

**Comparators not run here (§5):** the Hu-2016-style estimator and Image-as-an-IMU.
Out of scope for this cheap step; stated.

**Cost:** one L4 run if the MPS smoke times it above minutes per frame. Estimated per frame
on L4: 2 × (inner restore about 15 s + fit about 30 s) + 2 final DPIR CG 300 restores (A2 and
blind, about 45 s each) ≈ 3.0 min, so 20 frames plus setup is about 75 min, about 2 units. The
cap is proposed to the user after the MPS smoke times one frame. Local unit tests (partition,
guard, reading zones) and an MPS 1-frame smoke come first.

**Never:** V1 like-for-like frames, V1 val/test, S test, 016 frames; no GT in any fit step.

**Audit (auditor, 14 Oct, on 6a06499): plan (a)→(b)→(c) and spec accepted, with:**
- **M1, identifiability test (local, before any GPU time):** 3 S dev cases (not the 20 V1
  frames), whose true H is the clean-gyro H (nuisance 0, w 0). The fit starts from t_d ±10 ms
  plus a 0.5° rotation offset, one axis per case: (+10 ms, x, +0.5°), (−10, y, +0.5°),
  (+10, z, −0.5°). The full K = 2 procedure runs.
  - **PASS** iff it recovers ≥ 50 % of the scaled parameter error (gate_g units, Euclidean)
    on ≥ 2 of 3 cases, AND on every case the held-out residual at the truth is below the one
    at the perturbed start.
  - **FAIL:** stop and report, no GPU run. M1 is what separates "NONE because the objective
    is blind" from "NONE because the H family has no reachable gain".
- **M2, 2-fold:** each round restores x̂1 from P1 and x̂2 from P2 and fits
  L = reblur(x̂1 on P2) + reblur(x̂2 on P1). The guard compares the 2-fold held-out residual
  with x̂1, x̂2 re-restored under each H (A2 and final), not the quantity just minimised.
- **M3, GT isolation:** the fit sees a scene copy without the sharp image. The V1 reference
  is read only after the fit returns. A test runs the fit with a NaN sentinel sharp image
  and requires finite results.
- **Also:** per-round parameters and losses are logged (K = 1 vs K = 2 visible); the inner
  restorer's PSNR at A2 is logged per frame (descriptive); a NONE is conservative (A2 was
  calibrated on these frames). The cost of about 2 units, rising with 2-fold to about 3, is
  re-timed by the MPS smoke and put to the user.
- **Implementation:** `examples/blind_fit.py` (modes `s-ident` for M1 and `v1`);
  `tests/test_blind_fit.py` (8 tests: folds, zones, guard, NaN-sentinel isolation).

**A3 M1 result (14 Oct, MPS, local; `reports/blind-fit-m1/`): FAIL. No GPU run, per M1.**
- On case 1 (S dev case 2; t_d +10 ms, δr_x +0.5°), the held-out residual at the TRUE H
  (0.00566) is above the one at the perturbed start (0.00548). The fit then moved further
  from the truth: scaled error 10.0 → 15.8, t_d +10 → +14 ms. A failure on any case fails
  M1's "every case" clause, so cases 2–3 were not run (7.6 min per case on MPS).
- **Post-failure diagnostic** (descriptive; S case 2 only; uses its sharp image;
  `diag_post_failure.py`). The perturbation is not invisible:
  - the clean-blur floor is 2.4e-5 at the truth vs 1.9e-3 perturbed (×79);
  - the 018 untrained restoration is 18.16 dB at the truth vs 15.17 dB perturbed (−3.0 dB);
  - the scene's H at nuisance 0 equals dev_case's H (max difference 3e-13).

  So the objective is blind to an H error that costs 3 dB. It is not a weak test.
- **Likely mechanism** (the auditor's flagged risk, not tested): with 64 px blocks, the
  held-out prediction is mostly inpainting of block interiors the restorer never saw, plus
  noise. The H signal sits only in a band about one blur extent wide at block edges.

## Amendment 4 — blur-model score scan (DRAFT, 14 Oct, for audit; before any output)

**Why:** 015 A3 check M1 (blind blur-model fit by held-out reblur) failed. With x̂ free, a wrong H
re-blurs as well as the right one; only the prior separates them (auditor, 14 Oct). Before any
new fit, scan which GT-free score has its minimum at the true H on S. Local MPS, no GPU units.

**Cases:** the 3 S dev cases of A3 check M1 (`dev_ids[:3]`); true H = clean-gyro H (nuisance 0,
w 0). No sharp image is read. Never S test, V1, or 016 frames.

**Grid (19 points per case):** t_d from −20 to +20 ms in 2.5 ms steps (17), all else at truth;
plus a rotation offset of −1° and +1° on the case's M1 axis (x, y, z for cases 1–3).

**Fixed per case:** support M = the scene's support at the truth (valid & ~light) for every
point, so the mask does not move with H; σ = max(blind σ of y on M, 7.65/255) (floor3).

**Restore:** x̂ = the 018 model untrained (frozen DRUNet, 8 iterations, CG 10), full support.

**Scores (lower = better H), D = frozen DRUNet at σ:**
- (a) **heldout:** A3's 2-fold held-out reblur. Negative control; expected to fail.
- (b) **red:** [mean_M (Hx̂ − y)² + mean_M (x̂ − D(x̂))²] / σ², λ = 1 frozen.
- (c) **sparsity:** ‖∇x̂‖₁ / ‖∇x̂‖₂ on M (Krishnan et al. 2011).
- (d) **denoiser:** mean_M (x̂ − D(x̂))² / σ².

**PASS** (per score) iff on ALL 3 cases: (i) its argmin over the 19 points is a t_d point within
2.5 ms of the truth; and (ii) its value at t_d −10 ms, +10 ms and at both rotation offsets is
≥ 1.05 × its value at the truth.

**Choice:** among the passers, the largest worst-case rise (min over cases and those 4 points of
value / value at truth). It is frozen, then A3 check M1 is rerun with it (w bounded or frozen),
then V1. **If none passes:** the GT-free fit line stops; fallback is the 019 hypernetwork
(RecipeNet) learning H errors supervised, and the V1-train download question goes to the user.

**Implementation:** `examples/blur_score_scan.py`; `tests/test_blur_score_scan.py` (8 tests:
grid, pass zones, one-step tolerance, flat rotation, choice, sparsity sign). Cost about 3
restores × 19 points × 3 cases on MPS, timed by a 1-point smoke after this commit.

**Audit (auditor, 14 Oct, on 649c72c): accepted, with 2 changes (applied):**
- **Runtime:** heldout (a) runs only at t_d −10, 0, +10 ms. It is a descriptive control and no
  longer a candidate; the candidates are (b) red, (c) sparsity and (d) denoiser. One case per
  process (`--case-index`, each about ≤ 10 min), rows written per case, then a judge-only call.
- **Support caveat:** M is fixed at the truth here, to isolate the score from mask changes. A
  real fit's support moves with H, so a pass here is necessary, not sufficient. The rerun of A3
  check M1 must use the fit's own support per iteration, as A3 does. That M1 rerun is the gate.
- **Small:** the restored PSNR per grid point is logged (descriptive), with the sharp image read
  only after every score of the case is computed.
- **Accepted as drafted:** per-pixel means over σ²; D at the floor3 σ; rotation points in the
  rise clause; largest-worst-rise choice; the stop rule.
- **Implementation fix:** the scan's gyro window is widened to 6 samples (4.76 ms each) per
  side, because 018's PAD 4 does not bracket t_d = ±20 ms (`s_scene(..., pad)`).

**A4 result (14 Oct, one L4, session scan-1158, code 2267528, 11:58–12:38, about 1.15 units; cap
raised 0.8 → 1.5 by the user mid-run; `reports/blur-score-scan/`): NO SCORE PASSES. The GT-free
fit line stops, per A4.**
- Gate: S case 2 at the truth reproduced the MPS smoke within 0.005 dB.
- No candidate meets the rule on all 3 cases (S dev 2, 6, 11):

  | score | argmin (case 2 / 6 / 11) | worst rise (needs ≥ 1.05) |
  |---|---|---|
  | red (data + denoiser residual) | +12.5 / −20 / −5 ms | 0.94 |
  | sparsity ‖∇x̂‖₁/‖∇x̂‖₂ | −2.5 / −15 / −5 ms | 0.96 |
  | denoiser residual | −15 / +17.5 / +5 ms | 0.78 |

- The held-out control (A3's score) is again lower at a wrong t_d on 2 of 3 cases (case 2 at
  +10 ms, case 6 at −10 ms).
- Descriptive (sharp image read after scoring): restored PSNR peaks at the truth on every case
  (t_d ±10 ms costs 2.4–4.4 dB), so the H error is real and large while every GT-free score
  stays flat or prefers a wrong H. A ±1° rotation offset moves PSNR by ≤ 0.3 dB, so the rotation
  clause was near-unreachable for any score; the t_d clause alone already fails all three.
- **Scope (auditor, on f5e1232):** none of 4 NR scores (held-out reblur, red, sparsity,
  denoiser residual), with the CG-10 018 restorer, identifies t_d on 3 S cases. This is
  not a claim that GT-free fitting is impossible.
- **Rule-design lesson:** the ±1° rotation rise clause was close to unreachable (±1° moves
  PSNR ≤ 0.3 dB on S). Future scans size each offset by its PSNR cost first.
- Disclosure: the pre-audit timing smoke also scored td−20 on case 2 (after the rule was
  committed); the auditor ruled it harmless.
- **Next (A4's stop rule):** the 019 fallback. RecipeNet learns H errors supervised from
  training data; the V1-train download question goes to the user.
