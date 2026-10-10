# Protocol 015: gyro-anchored correction (session calibration + per-frame translation)

**Status: DRAFT, 10 October 2026. Not frozen. No fit has been run.** It is frozen by a
commit tagged `freeze-015` after the auditor's review. Protocol 002 Amendments 1 and 2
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
  - **Primary:** a fronto-parallel plane, n = (0, 0, 1), giving 3 parameters per frame.
  - **Secondary:** a general plane (+2), only if the primary passes G.
  - Sign convention: this formula. Hu 2016 eq. 11 writes +T; ours is the negated
    camera-motion form.
- **Session parameters** θ_s = [t_d, b_x, b_y, b_z, δr_x, δr_y, δr_z], on the existing
  `exposure_homographies` nuisance vector.
  - **Session unit (primary):** one video.
  - **Secondary unit:** pooled by capture day.
- **Frame parameters** θ_f = w.
- **Rate sign** is fixed from the documented sensor convention and never fitted
  (`reports/blind-axes.json`).
- **During any fit,** the pose count N and the support mask are frozen at their A2 values.
  `t_d` is restricted to one IMU sample interval around its start, or handled piecewise.

## 3. Identifiability analysis (runs before any blind fit)

- **Confounds stated in advance:**
  - Per frame, constant bias b and lateral w give near-identical uniform drift
    (f·b·τ against f·w·τ); they differ only through perspective at the image edges.
  - δr is confounded with the direction of w.
  - t_d needs angular acceleration within the exposure.
- **Measurement:** on V1 train, or V1 val if no train subset can be fetched, at the
  ground-truth sharp image:
  - the Gauss–Newton Hessian of the forward floor ‖H_θ x_gt − y‖² on the support;
  - computed per frame, and pooled per session;
  - reported as eigenvalues, condition numbers and the leading weak directions.
- **Rule:**
  - Parameters whose pooled Hessian eigen-direction has relative curvature below 1e-3 of the
    largest are held at their A2 values.
  - This rule is applied before G and recorded in the report.

## 4. Gate G: oracle upper bound

**Data and sample:** a seeded sample of 10 V1 val videos × 5 frames, in which no frame
contributes to the identifiability analysis.

**Procedure:**
1. Fit θ_s (per video) and θ_f (per frame) with oracle access to the ground-truth sharp
   image, minimising the forward floor.
2. Restore with DPIR (frozen DRUNet, 8 stages, CG cap 300, blind σ per A4), once with H at the
   A2 calibration and once with H at the oracle-fitted θ. The prior is identical in both.

**Rule (PSNR at the video level, paired, bootstrap 10,000 draws, fixed seed):**
- **Pass:** mean gain ≥ 0.30 dB **and** the 95 % lower bound > 0.
- **Fail:** the M5/translation line stops. The negative result is reported.

**Also reported:**
- the floor reduction from θ_s alone, θ_f alone, and both;
- the zero-injection V1 floor.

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
