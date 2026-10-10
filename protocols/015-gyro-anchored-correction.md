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
