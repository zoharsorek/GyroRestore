# Protocol 018: trained unrolled gyro solver (M0 un-shelved)

**Status: DRAFT, 12 October 2026. Not frozen. Nothing is trained or implemented beyond M0's
existing code.** It is frozen (tag `freeze-018`) after the auditor's review. No compute runs
before the freeze, and every compute stage in §8 needs the user's go.

## 0. Decision record

- **11 October, user:** "we see that setting the noise level has significant influence on the
  restoration quality, so I think we can consider fitting this specific parameter to the
  training sets (deep-unfolding style)". Also: "maybe we can think of a hypernetwork that
  generates the weights that determine sigma from context?"
- **11 October, auditor:** best choice is M0 with the denoiser fine-tuned end to end as the
  main lever. A context MLP gives per-stage (ρ, σ). A per-pixel data-weight map W is an
  ablation. Gate on the full 583-image S dev.
- **12 October, user:** the goal includes beating the baselines on the real sets' metrics. "we
  cant train on them, but we must keep in mind that our pipeline should address real world
  restoration". Compute runs on GPU only, never on the Mac.
- **Reversals:** this reverses the 10 October shelving of M0 training. 016's recipe network
  stays frozen and separate; 018 does not train H.
- **Evidence for the design:**
  - S0(a): even the oracle σ adds at most +3.0 dB on S dev against a −6.3 dB gap, so the
    prior has to learn the data, not only σ.
  - A7: our synthesised noise matches the S test inputs.
  - A8: the paper's GyroBlur-Real TopIQ is not reproducible; head-to-head only.

## 1. Claims this protocol can support

- **C1 (primary):** mean PSNR / SSIM on the S test (640) and GyroVD-Syn test. The comparison
  is against B6's published 27.28 / 0.7803 and GyroDVD Table 2's retrained B6, 32.34 / 0.8458.
  Scored once, after the freeze of a single checkpoint.
- **C2 (real):** on GyroBlur-Real and GyroVD-Real, same-pipeline head-to-head against B6 under
  the claim rule in §6. A comparison with the paper's NIQE uses A8's pinned setup (raw path,
  MATLAB-style NIQE).
  - **Prerequisite for C2(c):** the per-device GyroVD-Real calibration (002 part 6 G3), which
    is not done yet. Without it, C2 cannot be claimed.
- **C3 (attribution):** what training adds over untrained DPIR with floor3 σ, read from §7's
  ablations on S dev.

## 2. Model

- **Unrolled HQS:** M0 (`src/gyrorestore/unrolled.py`):
  - our analytic H from the gyro, fixed and never learned;
  - 8 iterations, with truncated CG differentiated through (no implicit differentiation);
  - one shared colour DRUNet, initialised from KAIR `drunet_color` and fine-tuned.
- **Context MLP (the hypernetwork):** input (log blind σ, log Poisson a, log Gaussian b).
  - a and b are fitted per image from the input alone, by the flat-region std-vs-brightness
    profile (A7's measure).
  - Output: per-stage multiplicative corrections to DPIR's (ρ, σ), identity at
    initialisation (M0's zero last layer). The untrained model is therefore exactly DPIR
    with blind σ, and the floor3 rule is not built in.
- **Not in the first pilot,** each needing an amendment:
  - the per-pixel data-weight map W;
  - sat_mask and support mask as prior inputs.
  - Reason: the shortest path to the pilot's question is whether training closes the gap.

## 3. Training data and curriculum

- **Images:** S train, the 4,917 non-dev images (002 C1), each with its avg_blur, sat_mask,
  sharp image and gyro window.
- **Noise:** RSBlur synthesis per sample (`rsblur.sample`, `rsblur.synthesize`, train.py
  draws), unchanged; A7 confirmed it.
  - **Coverage check (auditor):** the pilot logs the blind σ of every training input. It
    confirms the sampled distribution covers the S test's upper tail (p90 13.9/255).
  - The synthesis is never tuned to the test set. If coverage fails, an amendment decides.
- **Gyro error:** H is built from a corrupted gyro window by `recipe.draw_corruption` (016's
  kinds), ramped from 0 to full strength. The blur itself always comes from the clean gyro.
  - This is the real-world robustness lever, as in B6's own gyro-error curriculum.
- **Crops:** 128², then 256², using the E3 crop operator (002 A2 part 4).
- **Loss:** mean squared error on the valid support (PSNR loss, as B6).
- **Precision:** AMP on the prior only.
- **Limitations:** the noise model is the S22 camera, while the real sets come from other
  phones (Pixel 9 Pro XL, S23 and others).

## 4. Selection

- Checkpoints are selected by mean PSNR on the full 583-image S dev only, also reported in
  saturated-fraction strata (A7).
- No learning rate, early stop, curriculum or architecture choice is made after seeing any
  real image or any test set.

## 5. Real-world rules

- No training, tuning or selection on any real set.
- **Pilot visual sanity check (auditor, 12 October):**
  - Allowed images: the 10 GyroBlur-Real calibration scenes and seeded drone frames.
  - Qualitative only. Nothing they show may inform any training choice.
  - Each viewing is logged in the run log.
  - These images stay excluded from every real-set score.
- **Final real scores:** computed once, after the freeze. Rows: B0, B6 (zero-shot), untrained
  DPIR floor3, and 018.

## 6. Artefact guard and the real-set claim rule (to be fixed before any output)

- **Ringing measure:** output-only, the same code for every arm.
  - Edges: Canny on B0 with fixed thresholds (to fix: 50/150 on 8-bit luma, edges at least
    3 px from the border).
  - **Overshoot:** the mean of max(excursion beyond the local plateau within ±6 px along the
    gradient) / step height.
  - **Halo:** high-pass energy in flat bands 3–10 px from edges, relative to B0's.
  - **Validation:** a sanity check, not a selection, on A6's existing panels, where ringing is
    known. The measure must rank ours above B6 there.
- **Claim "ours beats B6 on real NR metrics" only if all of these hold:**
  - (a) NIQE and TopIQ both improve, with the scene-bootstrap one-sided 95 % bound past 0;
  - (b) overshoot and halo are non-inferior to B6, within a margin of +10 % relative;
  - (c) R1 rotation error on GyroVD-Real is no worse.
- Otherwise the result is reported as "NR win confounded by artefacts".
- The ethics-gated preference study (part 1 §B4) remains the arbiter for perceptual claims.

## 7. Arms and ablations (S dev)

- untrained DPIR with blind σ (the 018 model at initialisation);
- untrained DPIR with floor3;
- 018, schedule only (MLP trained, DRUNet frozen);
- 018, full (MLP + DRUNet);
- B6, for reference.

## 8. Compute stages (each needs the user's go)

1. **Profiling, L4, under 1 unit:**
   - s/step, peak memory and data wait at 128² and 256²;
   - CG steps {5, 10} and iterations {4, 6, 8};
   - non-dev images only, and no metric.
   - It fixes the pilot's batch size, CG steps and iterations.
2. **Pilot, 5–10 units, GPU chosen from profiling:**
   - 018 full, with the dev curve every N steps.
   - **Continue criterion (set now):** the 583-dev mean PSNR at the pilot's end is at least
     +0.5 dB over untrained DPIR floor3 on the same dev, and still rising over the last
     third. Otherwise stop and report.
3. **Full run:** budget proposed to the user with the pilot's numbers.

## 9. Open items for the auditor

- the coverage criterion's exact form;
- Canny thresholds and the ±6 px window;
- the +10 % margin;
- whether schedule-only (§7) belongs in the pilot or after it;
- the a, b fit method.
