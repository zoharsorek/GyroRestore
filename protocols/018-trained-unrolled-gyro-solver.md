# Protocol 018: trained unrolled gyro solver (M0 un-shelved)

**Status: FROZEN, 12 October 2026 (tag `freeze-018`), after the auditor's review. Low-noise
share = 0 for the pilot. Previously: DRAFT. Not frozen. Nothing is trained or implemented beyond M0's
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

- **C1 (primary):** mean PSNR / SSIM, scored once on the frozen final checkpoint (§4).
  - **S test (640):** against B6's 27.28 / 0.7803.
  - **GyroVD-Syn test:** the primary row is 018 against B6 zero-shot. Both are trained on S
    only, so the comparison is like for like.
  - GyroDVD's retrained B6 (32.34 / 0.8458) appears as a separate, labelled reference:
    "trained on GyroVD; not like-for-like". It is never C1's comparator.
  - **Data disparity, stated next to every C1 number:** B6 trained on all 14,600 S train
    images (dev included); 018 trains on 4,917.
  - **Access:** scoring S test again needs a 002 amendment (access 4), and V1 test needs the
    Freeze B rule. Both are written and committed before either test is scored.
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
- **Base schedule:** DPIR's schedule on floor3 σ = max(blind, 7.65/255), the validated
  deployable rule.
  - Reason: S training (RSBlur σ ≳ 4/255) never shows the MLP near-noiseless inputs, so a
    blind-σ base would extrapolate into the −5 dB V1 failure on low-noise inputs.
- **Context MLP (the hypernetwork):** input (log blind σ, log Poisson a, log Gaussian b).
  - a and b are fitted per image from the input alone, by least squares of the flat-region
    variance against brightness (A7's measure).
  - **Fallback:** with fewer than 2 populated brightness bins (each needs more than 500 flat
    pixels), set a = 0 and b = blind σ², and flag the image. The fit residual is logged.
  - **Output:** per-stage multiplicative corrections on the floor3 schedule's (ρ, σ),
    identity at initialisation (M0's zero last layer). The untrained model is therefore
    exactly DPIR floor3, the same as the continue-criterion reference.
  - **Extrapolation guard (auditor, freeze condition):** the MLP's context inputs are clipped
    to the per-feature min/max of the training-input log (recorded in training, applied at
    inference). Each σ correction factor is bounded to [0.5, 2] by tanh scaling, so
    σ_k ≥ 0.5 × the floor3 base everywhere.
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
    passes if at least 10 % have blind σ ≥ 13.9/255 (the S test's p90) and the maximum is at
    least the S test's maximum.
  - **Optional low-noise share:** a small fraction of low-ISO, near-clean draws, so the MLP
    sees low-noise inputs. This is distributional, not tuned to the test. The share is fixed
    at the freeze.
  - The synthesis is never tuned to the test set. If coverage fails, an amendment decides.
- **Gyro error:** H is built from a corrupted gyro window by `recipe.draw_corruption` (016's
  kinds), ramped from 0 to full strength. The blur itself always comes from the clean gyro.
  - This is the real-world robustness lever, as in B6's own gyro-error curriculum.
- **Crops:** 128², then 256², using the E3 crop operator (002 A2 part 4).
- **Loss:** full-frame mean squared error (PSNR loss on all pixels, as B6). The data term
  stays on the support. Reason: S0(a)'s biggest deficits are borders (23.1 vs 27.2) and
  saturated lights (14.6 vs 20.3), where only the prior can help. Dev reports support,
  border and light-region PSNR.
- **Precision:** AMP on the prior only.
- **Limitations:** the noise model is the S22 camera, while the real sets come from other
  phones (Pixel 9 Pro XL, S23 and others).

## 4. Selection

- **002 A4 is kept:** the final checkpoint, with no dev-based selection. S dev (all 583
  images, also reported in saturated-fraction strata, A7) is used only for §8's continue
  and stop criteria and for the §7 ablations.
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
  - **Edges:** Canny on B0's 8-bit luma, thresholds 50/150, at least 3 px from the border.
    Edges with step height under 0.05 (on [0, 1]) are excluded, so noise isn't scored as
    ringing.
  - **Overshoot:** the mean of max(excursion beyond the local plateau within ±6 px along the
    gradient) / step height.
  - **Halo:** the energy of a 5 × 5 Laplacian of Gaussian (σ = 1) in flat bands 3–10 px
    from edges, relative to B0's.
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
- 018, schedule only (MLP trained, DRUNet frozen): run after the pilot, and only if the
  pilot passes. It answers attribution;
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
     +0.5 dB over untrained DPIR floor3 (the model at initialisation) on the same dev, and
     still rising over the last third. Otherwise stop and report.
   - **Hard stops:** a non-finite loss, or a dev PSNR more than 1 dB below the start.
3. **Full run:** budget proposed to the user with the pilot's numbers.

## 9. Review record

- **12 October, auditor review of `2f8645a`:**
  - must-fix items: full-frame loss, floor3 base, C1 comparator parity, keep A4;
  - smaller items: data disparity, R1 prerequisite, hard stops, a/b fallback, edge-height
    and filter details;
  - answers to §9: coverage rule, schedule-only after the pilot.
  - All are applied in this revision.

## Amendment 1 — 12 October 2026 (pilot reference and dev schedule; before launch)

**Why:** profiling (`9e19f5c`) fixes the pilot as 128² crops, CG 10, 8 iterations and about
30k samples on one L4. With CG 10, the model at initialisation is not exactly DPIR floor3
(CG cap 300), so part of any gain could come from compensating truncation. The auditor
agreed to a stricter reference at zero extra compute.

**Dev noise:** every dev input is synthesised exactly as S0(a) (`s0a_matched_gap.py`):
- `rsblur.sample(np.random.default_rng(case))`;
- `rsblur.synthesize` on the full CPU float32 frame with `torch.Generator().manual_seed(case)`.

**Reference:** S0(a)'s noisy DPIR floor3 rows at CG cap 300 on its 60 dev cases (mean 19.93),
paired by case.
- **Truncation gap:** init (CG 10) − DPIR (CG 300) on those 60.

**Dev schedule:**
- **init and end:** the full 583;
- **2/3 point:** a fixed stratified subset of 150. It is drawn by `random.Random(0)` within
  saturated-fraction terciles (computed on the inputs, 50 per tercile), and it is used only
  for the "still rising" check.

**Continue criterion (replaces §8.2's), all three required:**
- (a) end − init ≥ +0.5 dB on the full 583;
- (b) end − DPIR floor3 (CG 300) ≥ +0.5 dB on the 60-case subset, paired;
- (c) end − 2/3 > 0 on the 150-subset.

The hard stops stand, and so does a cost stop: if the first dev pass's measured time
projects a total above 12 units, the job stops.

## Amendment 2 — 12 October 2026 (full 2 × 2 attribution; before any pilot output)

**Why:** user, 12 October: "if we're doing both, we cant ablate". §7's schedule-only arm
alone cannot separate the denoiser's effect from the interaction. A denoiser-only arm
completes a 2 × 2.

**Arms (replaces §7's 018 rows):**
- **untrained:** DPIR floor3 (the model at initialisation; the pilot's init pass);
- **σ only:** the context MLP trained, DRUNet frozen at KAIR `drunet_color`;
- **denoiser only (new):** DRUNet fine-tuned; the MLP is not trained and stays at identity,
  so the schedule is exactly floor3;
- **both:** the pilot (018 full).

**Order and rules:**
- The pilot runs first as the go/no-go, unchanged (`071a7dc`).
- The two ablation arms run only if the pilot passes Amendment 1's criterion. They run in
  parallel on two L4s with everything else identical to the pilot: data, seeds, crops,
  samples, optimizer, learning rates for the trained part, dev schedule and stops.
- Attribution is read on the full 583 dev at the end checkpoint of each arm. The
  interaction is both − σ only − denoiser only + untrained.
- No arm's result changes the pilot's checkpoint or the full-run recipe without a further
  amendment.

**Cost:** about one pilot each (about 10 units per arm on an L4). This needs the user's go
with the pilot's measured cost.

**Analysis additions (auditor review of `81e26a0`, before any output):**
- **One training seed per arm:** each main effect and the interaction are reported with the
  paired dev bootstrap CI over scene groups, labelled "conditional on one training seed".
  Differences under about 0.2 dB are treated as not attributable.
- **σ trajectory, recorded whatever the outcome:** the per-stage (ρ, σ) correction factors
  over the dev contexts, at the init, 2/3 and end checkpoints the pilot already saves. This
  is computed post hoc from those checkpoints, with no change to the pilot's code, and shows
  whether the schedule moved at all.

## Amendment 3 — 12 October 2026 (training context matches dev; smoke definition of done)

**Why:** the first smoke at `81e26a0` (21:58) showed the a, b fit falling back on 27 of 40
training crops (68 %). The A7 fit needs at least 2 brightness bins with more than 500 flat
pixels, and a 128² crop rarely has them. Training contexts were therefore mostly the
placeholder (a = 0), while dev contexts come from full frames. That is a train/dev shift
inside the MLP, and it would make the pilot unusable as Amendment 2's "both" arm. The user
stopped the pilot at 22:13, during the init pass. No pilot output was produced; the L4 cost
about 0.9 units.

**Change (training input only):**
- RSBlur noise is synthesised on the full frame with the same draws, then cropped. Synthesis
  is per pixel, so the crop's noise distribution is unchanged.
- Blind σ and the (a, b) context are computed on the full noisy frame with dev's estimator:
  the clean-gyro valid region minus sat_mask, as S0(a). Training σ and context are now the
  same statistic as dev's and as the S test's (the coverage targets p90 and max were full-frame
  values).
- The crop, the corrupted-gyro crop operator, the data term on the crop support minus
  sat_mask, the loss and the optimizer are unchanged.
- The whole-crop σ fallback of `071a7dc` is removed: a full-frame support is never empty.

**Instrumentation (no effect on results):**
- Dev cases are prefetched by loader workers; per-case seeds make this order-independent.
- The dev passes report time split into wait, estimate and model.
- A second cost stop runs at min(1000, samples / 2) training samples, using the measured
  seconds per sample. It stops if the projected total is above 12 units, and also reports
  the full-scale projection (30,000 samples, 583 + 150 + 583 dev cases).

**Smoke definition of done** (`examples/u018_smoke_dod.py`; the job launches the pilot only
if all pass). The smoke is 200 samples and 8 dev cases, with S0(a)'s cases first.
- **G0 (gated in the job):** the repo and data SHAs match, and `tests/test_unrolled.py`
  passes.
- **G1 complete:** the init and end dev passes, the criterion, coverage and the measured
  projection are all present, and the smoke did not stop.
- **G2 finite:** every dev PSNR is finite.
- **G3 dev parity:** each dev case's blind σ equals S0(a)'s `noisy_sigma` (relative 1e-4), so
  the dev synthesis is S0(a)'s.
- **G1b clip range:** the training [lo, hi] context range is recorded and finite. The pilot
  records its own range in report.json and in each checkpoint.
- **G2b train loss:** the per-step losses are finite, and the second-half mean is at most
  1.5 × the first-half mean. This is a blow-up detector: 25 noisy steps under warm-up.
- **G4 S0(a) level (a bug detector, asymmetric):** DPIR300 − 1.5 dB ≤ init (CG 10) ≤
  DPIR300 + 0.3 dB, as the mean over the paired S0(a) cases, with per-case values reported.
  Truncation can plausibly only cost; beating the full solve by more than 0.3 dB signals a
  wrong σ base, H or seed.
- **G5 context:** the training a, b fallback share is at most 0.10.
- **G5b context parity:** each dev context feature's median lies inside the training
  [lo, hi], so the clip does not bind at dev. Training and dev medians and ranges are
  reported.
- **G6 cost:** the measured full-scale projection is at most 12 units, the cap the user
  approved.

A failure of any other gate is a bug, fixed before any relaunch.

**G6 fallback, agreed now (auditor):**
- **(a) Adopted regardless:** the dev init pass is shared across all 2 × 2 arms. The untrained
  model and the seeds are identical, so this saves about one dev pass per ablation arm.
- **(b) Projection 12–16 units:** the pilot does not launch. The measured numbers go to the
  user: raise the cap, or cut the samples to 20k with the continue criterion unchanged.
- **(c) Projection above 16 units:** fix the speed first, guided by the timing split. If
  "wait" dominates: more loader workers, or pre-synthesised dev noise. If "model"
  dominates: larger CG-cache entries, or AMP for eval.
- Eval already runs under `torch.no_grad()`, with the operator cache on and no gradient on
  the poses.

## Amendment 4 — 12 October 2026 (lean pilot; pending the user's go)

**Why:** the smoke at `b820146` measured the full pilot at 32.9 units. Dev is model-bound at
about 10 s per full frame, which is intrinsic: 8 × (DRUNet + 20 CG applies). The auditor's
12 October audit proposed a go/no-go for at most about 5 units.

**Lean pilot (`--lean`):**
- every dev pass (init, 2/3 and end) runs on the fixed 150 stratified subset;
- 15,000 samples;
- everything else as A3.
- **Criterion:** A1's three parts on the 150. (a) end − init ≥ +0.5 dB; (b) end − DPIR300 ≥
  +0.5 dB on the S0(a) cases inside the 150; (c) end − 2/3 > 0.
- The full 583 is scored only for a model that will be reported.

**Engineering changes (run record):**
- the clean-gyro full-frame masks are precomputed on the GPU (σ and context only; the data
  term keeps the E3 crop-operator mask, which is asserted);
- one torch thread per loader worker.

**G4 replaced:** the untrained model at CG 300 must reproduce S0(a) within 0.1 dB, on 2 cases.
- init (CG 10) is +0.63 dB above CG 300 (smoke, 8 cases). This is recorded as a dev
  FINDING: early-stopped CG regularises.
- It is not a baseline improvement without a held-out check.

## Amendment 5 — 13 October 2026 (the next run is the lean 2 × 2; before launch)

**Why:** the user, 12 October: "the next run should answer whether training the denoiser and
generating the floor noise from context is beneficial and closes the gap with baseline". This
changes A2's rule that "ablations run only if the pilot passes A1".

**Run:** one L4, sequential, lean settings (A4), with the arms in this order:
1. both;
2. denoiser only (S0(a): the prior is the main lever, so the more informative arm runs second);
3. σ only.

Each arm's end checkpoint and report go to Drive, SHA-verified and reloaded, the moment the arm
ends (S9). A mid-run kill therefore loses at most one arm. The mask and init caches are built
once and reused.

**Short-circuit (pre-agreed):** if "both" ends with end − init < +0.2 dB on the 150, the other
two arms are skipped automatically and the VM is released. If everything trainable does
nothing, attribution is moot.

**Cost:**
- each arm stops on its own measured projection above cap/3, where the cap is the user's
  total;
- the VM backstop covers the whole chain plus downloads.

**Reading the results:**
- per arm: end − init on the 150 (the A1 criterion);
- the 2 × 2 effects, labelled "conditional on one training seed", with differences under
  0.2 dB not attributable (A2).
- **Gap to B6:** end_minus_b6 is reported as "dev, B6-favoured, small n". It covers the S0(a)
  pairs inside the 150 (about 15), and GDN was trained on every dev image (002 part 1 B3).
  Whether the gap closes is answered only on the S test (access 4, a new amendment), for the
  winning arm's final checkpoint only.
- The run also logs the widest corrupted-gyro path (the 128² crop guard). A non-zero skip
  count needs an explanation.

**A5 run record, 13 Oct:**
- u018x-0942 (0.55 units): Drive OAuth not completed, released unused.
- u018x-1012 (about 1.1): smoke, every gate PASS except G6_cost. The full-scale projection was
  5.87 against cap/3 = 5.33, because the one-off 150-case init pass (about 0.8) was charged to
  arm 1.
- The user then approved a total of about 19 units including the 1.65 already spent (option
  (a), full 2×2).
- Per-arm budgets are split to match the shared init: both 6.3 (it computes and caches the
  init); denoiser 5.25 and sigma 5.25 (they reuse it). The smoke's G6 gate uses 6.3. The margins (7 % on arm 1 and 3.5 % on arms 2–3 above the measured 5.87 and about 5.07) cover the rate scatter seen between L4 smokes (0.451 to 0.477 s per sample).
- Worst case if every arm stops at its budget: 1.65 + smoke about 0.7 + 16.8 = about 19.2.
- u018x-1223 (about 2.05 units, 12:23–13:43):
  - the smoke and DoD passed, all 14 gates (G6 at 5.68);
  - the 150-case init was computed and cached on Drive (21.217 dB);
  - arm "both" then stopped itself at its first projection, 8.62 units against a 6.3 budget.
  - Cause: `--lean` sets the dev passes but not the sample count, and job.sh passed no
    `--samples`, so the arm was set to the 30k default. The budget stop worked as intended;
    nothing was trained past 1k samples.
  - Fix for the rerun: job.sh passes `--samples 15000`. The pilot code is unchanged, so the
    init cache key still holds. `--lean` is to imply 15k in code after this run (a code change
    now would invalidate the cache).
  - The smoke is not rerun: same code, passed at 13:07.
  - Rerun budgets: 5.25 per arm (init cached for all three). Spent so far 3.7. Expected total
    about 18.4; worst case about 19.7.
- **Config preflight for the rerun** (auditor, 13 Oct). Before any training, job.sh parses each
  arm's real argv through the pilot's own parser and aborts (PREFLIGHT_FAIL) unless:
  - samples 15000, batch 8, crop 128, iterations 8, cg_steps 10, lean true, cg_check 0;
  - dev_limit and train_limit unset; device cuda; units_per_hour 1.7;
  - the arm and budget as listed above;
  - init_cache, mask_cache and persist all set.
  Tested locally: it passes for the three arms, and fails on the 1223 argv (samples 30000), on
  a wrong budget, and on a missing init cache.
- **Units ledger (A5):**

  | attempt | outcome | units |
  |---|---|---|
  | 0942 | no OAuth | 0.55 |
  | 1012 | G6 stop | 1.1 |
  | 1223 | sample-default stop | 2.05 |
  | total | | 3.7 |

## Amendment 6 — 13 October 2026 (σ arm alone, frozen DRUNet; before launch)

**Why:** the user decided not to fine-tune the denoiser (13 Oct). This replaces Amendment 5's
2 × 2 with a single question.

**Question:** with DRUNet frozen at its published weights, does a learned per-image,
per-iteration (σ_k, ρ_k) schedule beat DPIR's fixed schedule on S dev?

**Unchanged from Amendments 1–5:**
- the model: floor3; 8 iterations; CG 10; the context MLP with factors bounded to [0.5, 2],
  identity at initialisation;
- training data and sampler (A3), the optimiser and the MLP learning rate;
- 15k samples (`--samples 15000`, asserted by the preflight);
- the dev synthesis (S0(a)), the 150 subset (`reports/u018-subset150.json`) and the cached
  init (21.217 dB, 0c84c6a key);
- the stops: non-finite loss; more than 1 dB below init at 2/3; budget.

**Arm:** `--arm sigma` (Adam over the MLP only; DRUNet frozen). No other arm runs.
- Budget stop 5.25 units. Spent on 018 A5 so far: 3.7.
- The smoke is not rerun: same code, passed at 13:07.

**Primary result.** Δ = end − init on the 150, paired by case, reported with:
- a bootstrap 95 % interval over cases (10,000 resamples, `numpy.random.default_rng(0)`);
- the share of cases improved.

**Criterion** (replaces A1 for this arm):
- **Success:** both (a) and (c) hold. Then the saturation data-term weight (019 draft §5) is
  built onto this arm next.
  - (a) Δ ≥ +0.5 dB AND the interval's lower bound > 0;
  - (c) end − 2/3 > 0 on the 150 (still rising).
- **Null:** Δ < +0.2 dB, or the interval includes 0. σ tuning is then not a lever with this
  denoiser.
- **Weak positive:** 0.2 ≤ Δ < 0.5 with the interval's lower bound > 0. σ learning helps,
  but below the success bar. Nothing is built on it without a new amendment.
- **Dropped:** A1 (b) (end − DPIR floor3 CG 300 ≥ +0.5). CG 10 truncation alone puts init
  about +0.6 dB above it (smoke, 8 cases), so it passes without any learning.

**Secondary results (descriptive):**
- Δ per region (support / border / light) and Δ SSIM.
- **Matched oracle-σ reference** (auditor, 13 Oct). In the same job, on the same device, the
  UNTRAINED model at CG 10 is run with the scalar oracle σ on the 14 S0(a) cases inside the
  150:
  - the oracle σ is S0(a)'s recorded `noisy_oracle_sigma` (the std of observed − noiseless
    over the support);
  - the floor is off, as in S0(a)'s oracle arm.

  Two numbers are reported on those 14 cases as means with bootstrap CIs, both at CG 10 and
  both against the same init:
  - the learned Δ;
  - the oracle Δ.

  Their ratio of means is reported, labelled indicative (n = 14). The CG 300 S0(a) oracle
  gain (+1.68 mean on the 60) is not used as a denominator, since it mixes baselines.
- The preflight (A5 run record) asserts the σ arm's effective arguments.
- The gap to B6, labelled "dev, B6-favoured, small n".

**Analysis:** computed after the run from report.json rows by a committed script, written
before any output. One seed; a dev result, not a thesis claim.

**A6 hold (13 Oct):** the σ arm waits for the denoiser-swap stage 1
(`docs/denoiser-swap-spec.md`). A learned σ is denoiser-specific, so it runs on the winning
prior (auditor).

**A6 hold lifted (13 Oct):** the denoiser swap was screened out (Restormer −1.6 / −1.8 dB on
case 14 at 18–28× the cost; `docs/denoiser-swap-spec.md`). The σ arm runs on DRUNet as
written.

**A6 reporting rule (13 Oct, before launch; prompted by the 2-case MPS oracle smoke,
`reports/a6-oracle-smoke/`):**
- At CG 10 the scalar oracle σ added about 0 dB on cases 14 and 287 (−0.06, +0.00), against
  +0.26 and +0.97 at CG 300 (S0(a)).
- The learned / oracle ratio of means is therefore reported only when the oracle's 95 % CI
  excludes 0; otherwise "n/a".
- The verdict zones are unchanged. A6 has to win on the absolute criterion.

## Amendment 7 — 13 October 2026 (DRUNet fine-tuning arm; replaces A6 before launch)

**Why:** the user, 13 Oct: "lets perform fine-tuning DRUNet for S". This reverses the "exclude
denoiser fine-tuning" decision behind A6. A6 (σ arm) does not run. Its oracle smoke already
lowered σ's prior: at CG 10 the scalar oracle σ added about 0 dB on 2 cases. S0(a) also puts
most of the gap in the prior (noisy interior 0.74 share; about 4.5 dB on clean S with a frozen
prior).

**Question:** with the context MLP held at identity (DPIR's fixed schedule, floor3), does
fine-tuning DRUNet end-to-end through the unrolled solver beat the frozen DRUNet on S dev?

**Arm:** `--arm denoiser` (Adam over DRUNet only, lr 1e-5; the MLP stays at identity). It is
A5's second arm, unchanged. No other arm runs. The "both" arm is not run: σ adds about 0 at
CG 10 (A6 smoke), and one arm answers the user's question.

**Unchanged:** A6's list (model, data, sampler, optimiser, 15k samples, dev synthesis, the 150
subset, the cached init 21.217 dB at the 0c84c6a key, the stops), the preflight, and the
persisting of each checkpoint to Drive.
- Budget stop 5.25 units (A5's denoiser budget). Spent on 018 so far: 3.7.
- The smoke is not rerun on the GPU: the same code passed all 14 gates at 13:07 in "both",
  which trains DRUNet through the same path. A local MPS smoke of `--arm denoiser` runs
  before launch.

**Primary result and verdict zones:** exactly as A6 (Δ = end − init on the 150, paired; the
10k bootstrap CI with `default_rng(0)`; the share improved; success / weak / null), computed
by `examples/u018_a6_analysis.py` without oracle rows. On success, the next amendment decides
the S test access (A5: winning arm's final checkpoint only) and whether "both" runs.

**Secondary (descriptive):** Δ per region and Δ SSIM. The gap to B6 is labelled "dev,
B6-favoured, small n".
- **Real-set note:** a fine-tuned DRUNet is trained on synthetic noise only (RSBlur), so §5
  holds. Its real-set effect is unknown until the freeze; §6's artefact guard applies.

**Analysis:** the committed A6 script, written before any output. One seed; a dev result, not
a thesis claim.

**A7 audit (auditor, 13 Oct) and launch record:**
- **Cap:** the user's go names the GPU (L4) and the cap: either 5.25 (about 3 % above the
  expected 5.1, with a real risk of a false projection stop) or 5.6. Either cap stays inside
  the user's earlier approval of about 19 units (3.7 + 5.6 = 9.3). The budget stop and the
  preflight both use the cap.
- **Backstop:** no scoring wrapper. The VM unassigns itself at cap ÷ 1.7 h + 15 min after the
  job starts (start.py). The 2/3 checkpoint and its report are copied to Drive as soon as they
  are complete (job.sh, `MID_PERSISTED`), so they survive the backstop.
  - **Fallback if the backstop fires:** the 2/3 checkpoint is scored on the 150 later, in a
    short L4 job, and is reported as a 2/3 result with no "still rising" test.
- **"both" skipped (auditor agrees).** Limitation, recorded: a per-iteration learned σ_k with
  a fine-tuned prior is untested here. The evidence against σ is a scalar oracle on 2 cases.
- **Local checks before launch:**
  - MPS smoke of `--arm denoiser`: 40 train images, 16 samples, 2 dev cases, 2:55 wall. It ran
    every stage: init, projection, 2/3, end, criterion, coverage.
    - DRUNet weights moved: +0.005 dB after 2 steps.
    - The analysis script ran on the smoke's report.
  - The preflight passes the A7 argv, and fails on a wrong budget, on the 30k sample default,
    and on arm "both".
  - The 2/3 copy waits for the report written after the checkpoint (fake-file test).
- **User's go (13 Oct): "go L4 5.6".** Cap 5.6 units: budget stop and preflight 5.6; backstop
  5.6 ÷ 1.7 h + 15 min = 213 min after start. 018 total if every stop fires: 3.7 + 5.6 = 9.3.

**A7 run record (u018d-2102, L4, 21:02–00:03, about 5.1 units; 018 total about 8.8):**
- The preflight was OK; the projection was 5.44 against the 5.6 cap; the 2/3 checkpoint was
  persisted (`MID_PERSISTED`), and so was the end checkpoint (`PERSISTED true`). The VM
  released itself at JOB_DONE; the backstop did not fire.
- **Primary:** Δ = end − init = **+2.26 dB** [95 % CI +1.95, +2.58] on the 150; 98.7 % of
  cases improved; Δ SSIM +0.082. 2/3: 23.50; end: 23.47 (init 21.22).
- **Per region:** support +2.57, border +1.35, light +1.15.
- **Verdict (frozen script): "between".** Δ ≥ 0.5 with CI low > 0, but end − 2/3 = −0.03, so
  it is not still rising. By the pre-agreed rule this is not "success": the gain plateaued by
  10k samples.
- **Gap to B6** (dev, B6-favoured, n = 14): −5.95 → −3.49 (closes 2.46 dB). end − DPIR floor3
  CG 300 on the same pairs: +3.58.
- Report: `reports/u018-a7/`. Checkpoints: Drive `thesis-data/u018/denoiser/`. One seed; a dev
  result, not a thesis claim.

## Amendment 8 — 14 October 2026 (V1 transfer check of the A7 checkpoint; before any output)

**Why:** the user, 14 Oct: "b + c", on the auditor's plan after A7. S test access is held until
the method is final, since at −3.5 dB vs B6 on dev it would spend the one-shot test to confirm
a loss.

**Question:** does the DRUNet fine-tuned on S (A7 end checkpoint) help or hurt on V1, where the
synthesis is different and nearly noiseless?

**Frames:** the 20 V1 calibration frames (`reports/v1-a2-calibration.json`). This is
development data that already informed floor3, IRLS c and the attribution, so it is a dev
check, not a claim. It never reads the 100 like-for-like frames, V1 val/test, S test or 016.

**Arms:** the 018 model at its A7 configuration (8 iterations, CG 10, MLP at identity,
floor3), with the A2 H (t_d = +5 ms), support = the operator's valid mask, and the same σ in
both arms:
- frozen: the published colour DRUNet;
- fine-tuned: the A7 end checkpoint (Drive `thesis-data/u018/denoiser/end.pt`).

**Metric and reading:** the V1 official evaluator on sRGB bytes. Δ = fine-tuned − frozen,
paired by frame, with a bootstrap 95 % CI (10,000 resamples, `default_rng(0)`) and the share
improved.
- **TRANSFERS:** Δ ≥ +0.3 dB and CI low > 0;
- **OVERFIT:** Δ ≤ −0.3 dB and CI high < 0 (fitted to S's noise model);
- **NEUTRAL:** otherwise.
- Also reported: Δ SSIM, each arm − B0, and the non-converged counts.

**Known confound (stated before output):** the prior was fine-tuned on S's 8-bit PNGs as
stored, while V1 frames go through the V1 pipeline's γ = 2.2 linearisation (`benchmark.read_gyrodvd_frame`). A
NEUTRAL or OVERFIT reading may therefore reflect the input domain, not S-specific noise.
- **Support differs from A7 (auditor):** S training and dev used valid & ~light (sat_mask);
  here the support is the operator's valid mask only, since V1 has no saturation mask. Both
  arms share it, so the pairing holds.

**Run:** examples/v1_transfer_ceiling.py, part "transfer". It runs in one L4 job with 019 §7's
ceiling test (same frames, shared loading), on the user's go with the cost.
- **Local checks (before any GPU run):** 7 unit tests (each reading zone, the boundaries, one
  frame carrying the mean, pairing). MPS smoke on frame 0 with the A7 MPS-smoke checkpoint as
  a stand-in, both parts: 290 s.
  - The A2 DPIR arm reproduced the committed L4 floor3 row (31.2969 vs 31.2968 dB); B0 is
    identical.
  - Disclosed: the smoke printed the ceiling Δ on frame 0 (+0.89 dB; the full-res fit floor
    ratio was 0.710 vs 0.706 stored). This is 1 of the 20 gate frames, seen after 019 §7 was
    frozen; no rule changes.
- **GPU gate:** the job first reruns frame 0 and stops unless the A2 arm is within 0.05 dB of
  the committed 31.2968.
- **User's go (14 Oct): "go L4 3".** A8 + 019 §7 on one L4, cap 3 units, backstop 3 ÷ 1.7 h
  + 15 min = 121 min after start.

**A8 run record (v1chk-0834, L4, 08:34–09:14, about 1.1 units; 018 + 019 total about 9.9):**
- Tests OK; the frame-0 gate passed (+0.00002 dB vs the committed row); the backstop did not
  fire. Report: `reports/v1-transfer-ceiling/`.
- **Transfer: NEUTRAL.** Δ = fine-tuned − frozen = +0.11 dB [95 % CI −0.55, +0.77]; 9/20
  frames improved; Δ SSIM +0.007. Each arm vs B0: frozen −0.47, fine-tuned −0.36. Per-frame
  Δ ranges from −2.11 to +2.99 (median −0.31).
- **Descriptive, not pre-registered:** the per-frame transfer Δ correlates with the ceiling
  Δ (Pearson r = 0.66, n = 20). The fine-tuned prior gains most where the A2 H is most wrong.
  This is consistent with training on corrupted-gyro H (016 draw_corruption), but it is a
  post-hoc observation on 20 dev frames.
- Neither hypothesis is excluded: S-noise overfit, and the γ-domain confound (stated before
  output).
- **Framing (auditor, 14 Oct):** the NEUTRAL transfer means A7's +2.26 dB did not carry over to
  V1. So far the A7 gain is S-specific and is not evidence for the real-data goal. r = 0.66
  (approx. 95 % CI [0.31, 0.85]) stays descriptive. If RecipeNet is trained, its per-frame Δ
  is recorded so the relation can be checked on fresh frames.
