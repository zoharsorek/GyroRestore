# Research progress record

The single, current record of what this thesis is doing, what has been measured, what was
decided and why, and what remains. It is written for later paper writing: every number
cites the committed report that produced it and the commit that fixed its rule before the
run. Superseded material is not kept in the working tree. The state before the
26 September 2026 cleanup is the git tag `pre-cleanup-2026-09-26`.

## 0. Scoreboard (method × benchmark; update whenever a run lands)


**5 Nov real-output filter sweep (§57):** user identified the original20-scene
DPIR-vs-GDN gallery; its saved metrics match exactly. Completed41 independent
post-filter settings across15 families (820 filtered images plus60 unchanged
references). The offline viewer supports linked crops and wipe comparisons.
Strong filters reduce ripple but also remove much edge energy; inspected027/063
crops retain large duplicates under the less destructive filters. No winning
filter or recovered texture is established. No training or sealed-data access.
[Results and provenance](../reports/s57-output-filters.json).


**5 Nov dual-PMA original-chain pilot (§56):** implemented independent descriptive
PMA conditioning of the refiner and spatial exposure-reweighting PMA around the
original one-stage CG → frozen DRUNet chain. RecipeNet, sigma/c predictor and
refiner train in every arm. Four matched64-update arms completed on existing
training draws; all256 updates converged. On development8, descriptor-only,
reweight-only and both change PSNR by−0.40315,−0.00525 and−0.40645 dB versus the
trained baseline (wins0/8,2/8,0/8). Removing the descriptor from the trained
combined model recovers+0.40767 dB. No promotion; real performance remains
untested for these endpoints, and held-out benchmarks were untouched. See
[retained report](../reports/s56-dual-pma.json),
[fixed plan](../reports/s56-pilot-plan.json), and §56 in019. New modules have
100% focused coverage; repository-wide coverage/lint gates remain unmet outside
these modules. The checkpoint reload audit is recorded in the retained report.


**5 Nov interface audit (§55):** live instrumentation of §54 on real calibration10
confirms gamma2.2/inverse and normalized sigma numerically. It does not certify
full colour/noise matching: camera-RGB-to-sRGB conversion is absent; all ten
input sigma estimates are at .03; post-GDN residual noise is not calibrated;
the historical noise rule differs; small out-of-range inputs persist. The25/255
cap was inactive on these images. No model/data changes. [Audit](../reports/s55-interface-audit.json).


**5 Nov staged optimization (§54):** completed 3,789 local updates across separate
RecipeNet/PMA warm-ups, joint motion fitting, and two independently trained post
arms. Published GDN/DRUNet stay frozen; every pass covers all 421 training draws.
Fixed final full-chain gain is +.01138 dB versus published GDN (4/8, negative
median), versus +.03020 dB for the post-only control (6/8). Full loses .01882 dB
to that control; removing RecipeNet or PMA also slightly helps. Trust reaches
.804, but the refiner lowers PSNR while improving L1. Real NIQE worsens and TOPIQ
improves; visual checks show smoothing without clear deblurring superiority.
No promotion or sealed evaluation. Twenty focused tests pass; complete
checkpoints reproduce saved real outputs exactly. [Results](../reports/s54-staged-chain.json),
[fixed protocol](../reports/s54-preregistration.json).

**5 Nov component-readiness audit:** §53 rereads historical evidence and verifies
raw logs/tensor changes, then runs fixed within-chain removal ablations. §52 is
functional, not a best-component or convergence result: RecipeNet/PMA transfer
remains unresolved; uncertainty is unused; the refiner had only229 updates; the
denoiser trust rose on all228 transitions. Fitting only that scalar on16 training
examples moves it .0211→.7225 and gains .03577 dB over §52 on dev8, but only4/8
beat published GDN and real NIQE worsens while TOPIQ improves. No promotion.
[Component assessment](../reports/s53-readiness.json), [ablations](../reports/s53-component-audit.json),
[scalar fit](../reports/s53-trust-fit.json). Split correction:10 calibration,
20 development-monitor, **69 sealed** scenes; prior `sealed70` labels were wrong.

**5 Nov unified-chain outcome:** §52 implements and trains one
RecipeNet → native PMA → GDN → DRUNet trust blend → refiner model. Two matched
229-update runs visit all 229 training contents once, drawn from the 421-example
pool. Full-chain fit8 gains +0.24543 dB versus published GDN; development8 gains
only +0.00090 dB (median −0.00954, 4/8 improve), failing the registered gate.
The +4.6592 dB advantage over the matched zero-field control is an ablation result,
not superiority over single-image SOTA. Real calibration10 NIQE/TOPIQ move slightly
favorably, without establishing real-image superiority. Complete 49.7M-parameter
checkpoints load without the older initialization checkpoints and reproduce real
scene003 bit-for-bit after encoding. Benchmarks remain reserved; no promotion.
[Results](../reports/s52-unified-native.json), [019 §52](019-hypernet-draft.md).

**5 Nov Astra direct-edit outcome:** actual GPT-6 Astra audited the trained branches
and implemented an opt-in confidence-weighted SAB. No gradient training: 86/100
registered restorer forwards, dev8 and real calibration10 only. Native half-recipe
weights gain +0.00147 dB (5/8); mass-aware SAB changes −0.000003 dB. On the separate
CG/DRUNet/refiner chain, half-recipe loses −0.02852 dB and half-refiner −0.05946 dB.
Both native edits slightly worsen aggregate real NIQE and TOPIQ; these are descriptive,
not ground-truth quality measures. No model promoted. There is no existing trained
serial checkpoint containing all requested components, so no all-components result
is claimed. [Results](../reports/s51-astra-direct-edits.json), [019 §51](019-hypernet-draft.md).

**5 Nov partial-backbone outcome:** §50 completed the authorized matched comparison
(421 examples, 458 steps per arm). Dev8 ΔPSNR versus published GDN: backbone-only
−0.0699 dB, joint −0.0783 dB, frozen modules −0.0012 dB. Joint loses to the tuned
control by .00844 dB (2/8 improve). All five endpoints including §49 were evaluated
on real calibration10; differences do not establish a real-image advantage.
Only the 26 allowlisted backbone tensors changed; no final benchmarks were opened.
No model promoted and no full unfreezing justified. See [paired results](../reports/s50-partial-joint.json)
and [019 §50](019-hypernet-draft.md).

**5 Nov joint-native outcome:** [019 §§47–49](019-hypernet-draft.md#47--joint-native-field-recipenet--image-conditioned-pma-2026-11-05)
implements and trains both RecipeNet and bounded PMA, including a detail-preserving
image branch, on 421 examples spanning 229 contents. The broader fixed runs still
fail transfer: joint development gains −0.322 / −0.477 dB, only 2/8 / 3/8 improve.
Original-training field error improves, while development error worsens; RecipeNet
remains the main source of regression and PMA does not rescue it. Stop these
candidates without promotion or a real-image superiority claim. Frozen GDN verified
unchanged; benchmarks remain reserved; all compute local. [Full results](../reports/s47-s49-native-adaptation.json).

**5 Nov work reopened by user:** both RecipeNet and PMA are now being trained in
the native input path under [019 §47](019-hypernet-draft.md), using field and image
supervision instead of parameter regression alone. PMA is image-conditioned and
bounded, GDN frozen, and held-out benchmarks remain reserved. The earlier stop
below applies to the parameter-regression route, not all learned gyro adaptation.

**5 Nov stop decision:** [019 §§45–46](019-hypernet-draft.md#45--broader-content-local-mps-pilot-2026-11-04)
completed the local 48-content pilot. Training fits pass, but both new-record
screens fail: full head -0.519 dB and timing-only -0.938 dB versus zero correction,
each improves2/8; physical oracle +0.835 dB,7/8. The matched16-content control also
fails. Stop under the user's dead-end condition: the tested fitting/augmentation/
content-expansion/timing-loss remedies do not produce reliable calibration. No
specific next architectural replacement is established; no PMA or real-image claim.
MPS is useful for preprocessing/calibration; canonical CPU support masks repair
a one-cell device disagreement, with failed artifacts preserved. No cloud spend,
upload or protected-data access. The prepared CUDA job is deferred, not awaiting
approval. Detailed hypotheses/limitations and all outcomes are in019.

**Later 4 Nov compute update:** Native MPS passes §44 preprocessing and batch16
gradient parity, with 7.7 s preprocessing versus CPU13.3 s and about 14.7× training
throughput. This removes the immediate paid-compute boundary below: CUDA smoke is
deferred, not awaiting action. The registered §45 broader-content pilot is running
locally (48 training contents, fixed heads/new-record screen, no real/CBSD68 access).

**4 Nov autonomous diagnostic sequence (§§40–44):** four corruptions per image with
matched preprocessing improve same-content fresh PSNR about 0.56 dB, largely through
timing estimation. Aggregate parameter calibration still fails. On eight additional
records, mean +0.90 dB is dominated by one +8.51 dB recovery; half worsen, and field
error worsens. Timing-only training does not fix transfer. See [019 §§40–43](019-hypernet-draft.md#40--multiple-corruptions-with-matched-preprocessing-2026-11-04)
for fixed protocols, failed gates and exact tables. These are adaptive synthetic
development results, not evidence of real-image superiority. PMA remains deferred;
backbone is unchanged; real/CBSD68/sealed sets untouched. A broader-content pilot
needs a compute quote. The §44 GPU timing/parity smoke is prepared and CPU-validated,
but awaits explicit paid-compute approval. No cloud session/upload/spend occurred.

**4 Nov matched-exposure update:** [019 §39](019-hypernet-draft.md#39--matched-exposure-16-frame-calibration-comparison-2026-11-04)
gives each of 16 frames 500 updates. Both calibration/NLL and plain MSE now pass fit
(96.94%/99.64% parameter MSE reduction), but fail fresh-corruption transfer on those
same images (27.48%/31.15% worse parameter MSE than initial; essentially unchanged
PSNR). This supersedes the concern that RecipeNet cannot fit these 16 records.
It does not establish real-image improvement. Next proposed diagnostic is multiple
corruption draws per training image with consistent preprocessing, before PMA.
The reused fresh set is development evidence. Pre-run rules are hashed in the SSD
artifact directory, not committed in a new Git commit.

**4 Nov diagnostic update:** [019 §38](019-hypernet-draft.md#38--one-frame-calibration-positive-control-and-gradient-audit-2026-11-04)
passes one-frame RecipeNet fitting: existing calibration loss reduces parameter MSE
99.78%, plain MSE reaches numerical precision, and all 28 local derivative checks
agree through the frozen native-input backbone. This is an optimization positive
control, not a real-image improvement. The §37 16-frame fitting/fresh-draw problem
remains; compare matched training exposure before attributing it to representation.
Rules were saved before execution as hashed artifact snapshots, not a new Git commit.

Every cell is a number with its report, or "not run". Official evaluators only. S test is a
reused test set since 002 Amendment 3 (access 3).

**Operator v1 tag (31 Oct, 019 §32, fix rule 2c3522b):** every S result computed with our own operator carries "[operator v1 (pre-timing-fix)]". A shared timing offset of ≈ −2.4 to −2.8 ms against GyroBlur-Synth's blur was found; these numbers are conservative, not invalid, and are not baselines for the post-fix run. The S-test 20.974 (b73f37f, 10 Oct) is tagged pending the analytic check of the real/analytic path (fix rule item 6) and is never re-scored on the sealed S-test. GyroDeblurNet's own numbers are unaffected.

| Method | S test-640 PSNR / SSIM (paper convention) | S test LPIPS | V1 GyroVD-Syn PSNR / SSIM / LPIPS (official evaluator) | R GyroVD-Real: R1 rotation error / failure rate | GyroBlur-Real NIQE / TOPIQ |
|---|---|---|---|---|---|
| GyroDeblurNet, paper | 27.28 / 0.7803 | not reported | not reported (S-trained, zero-shot on V1) | — | paper values to cite |
| B0 blurry input | not run | not run | 27.853 / 0.7646 / 0.3762 (20 unseen train videos × 5, `reports/v1-like-for-like/`) | not run | NIQE 8.40 / TopIQ 0.202 (89 scenes, `reports/gyroblur-real/`) |
| B6 GyroDeblurNet, our reproduction | **27.2759 / 0.78020** (`reports/protocol008-full640-reproduction-gate.json`) | not run | **28.679 / 0.7838 / 0.3723** zero-shot (same frames) | not run | NIQE 6.98 / TopIQ 0.326 (released real-data path); paper 4.47 / 0.548 NOT reproduced (A8 gate: unresolved discrepancy; NIQE explained by implementation, TopIQ max 0.324 over all input variants) |
| DPIR + analytic H (ours, current pipeline) **[operator v1 (pre-timing-fix)]** | **20.974 / 0.6377** [clean shipped gyro: more motion information than B6 had; not a B6-fair number, 019 §10]: −6.30 dB / −0.143 vs B6 paired, better on 2.0 % of images; 0 failures, 7 non-converged CG solves; A100 (`reports/s-test-baseline/`, rule `b73f37f`) | not run | **23.250 / 0.5822 / 0.4169**: −5.43 dB vs B6 [one-sided 95 % bound −6.01], −4.60 dB vs B0 (worse than the blurry input); 0/20 videos better than B6; 82 non-converged CG solves (rule `46c5afe`) | not run | not run |
| 018 A7: unrolled HQS (8 it., CG 10) + DRUNet fine-tuned on S train, floor3 (dev only) **[operator v1 (pre-timing-fix)]** | S dev 150: **23.47** vs 21.22 frozen [clean shipped gyro: not B6-fair, 019 §10]; **B6-fair input: 22.36 (−1.11 dB, CI [0.90, 1.33]); vs B6-fair on 14 pairs −3.93** (019 §10c), +2.26 [+1.95, +2.58], 98.7 % improved; vs B6 on 14 dev pairs −3.49 (was −5.95); plateaued by 2/3 (verdict "between") (`reports/u018-a7/`) | not run | not run | not run | not run |
| V1 dev checks, 20 calibration frames (018 A8, 019 §7; `reports/v1-transfer-ceiling/`) | — | — | transfer of the A7 fine-tuned DRUNet: +0.11 [−0.55, +0.77], NEUTRAL; oracle-H ceiling for DPIR floor3: **+1.36 [+0.63, +2.13], PASS** (A2 −0.62 → oracle +0.74 vs B0) | — | — |
| GT-free blur-model fit, S dev (015 A3 check M1; A4 score scan; `reports/blind-fit-m1/`, `reports/blur-score-scan/`) **[operator v1 (pre-timing-fix)]** | — | — | held-out reblur fit: M1 **FAIL** (prefers a wrong H costing 3 dB); score scan (red, sparsity, denoiser residual over t_d ±20 ms): **none passes** (scope: these 4 NR scores, CG-10 restorer, 3 S cases), so the GT-free fit line is stopped | — | — |
| V1 ceiling breakdown by parameter group, 20 calibration frames (019 §7b; `reports/v1-ceiling-breakdown/`) | — | — | of the +1.36 oracle gain: translation w +0.73 (alone) / +0.84 (removed), gyro bias b +0.49 / +0.52, rotation dr +0.08 / −0.01, t_d ≈ 0; nearly additive (Σ +1.28) | — | — |
| DPIR + analytic H, σ floor (ours, floor3 σ = max(blind, 7.65/255), A2 t_d = +5 ms; 002 A5) **[operator v1 (pre-timing-fix)]** | not run | not run | **28.052 / 0.7490 / 0.4441**: −0.63 dB vs B6 [one-sided 95 % bounds −1.17, −0.07], +0.20 dB vs B0 [−0.49, +0.86]; SSIM and LPIPS worse than B0 (over-smoothing); better than B6 on 36/100 frames, 5/20 videos; 0 non-converged; L4, B0/B6 reused from the A100 run (`reports/v1-lfl-floor3/`, rule `9a3d0cd`; floor3 chosen on the disjoint calibration frames) | not run | NIQE 6.63 / TopIQ 0.372: vs B6 −0.35 [−0.50, −0.20] / +0.045 [+0.030, +0.060]; BRISQUE n.s.; visibly more ringing (002 A6, descriptive) |
| DPIR + learned recipe (016) **[operator v1 (pre-timing-fix)]** | not run | not run | not run | not run | not run |

**Where the S gap to B6 sits (13 Oct; S0(a) dev rows, 60 cases, B6-favoured).** About 3/4 of
it is the interior under noise, about 1/5 is saturated lights, and borders are negligible. The
shares are the region MSE gap of DPIR floor3 vs B6, with per-case region shares fitted by NNLS
from the total MSE (fit error median 0.18 %, max 2.2 %; border = ~valid overlaps light, so the
split is approximate).

| condition | gap | support / border / light share | gap if that one region matched B6 |
|---|---|---|---|
| noisy | −7.27 dB | 0.74 / 0.04 / 0.21 | −2.94 / −7.07 / −6.37 |
| clean | −4.50 dB | 0.41 / 0.08 / 0.51 | −2.85 / −4.20 / −3.03 |

**Order for filling it:**
1. S test-640, our pipeline (002 Amendment 3).
2. V1: B6 zero-shot and our pipeline on the same frames. This is the like-for-like test where
   GyroDeblurNet has not seen the data. It needs a frame set compatible with the protocol;
   the 29 videos of 016 are reserved.
3. R1 on GyroVD-Real, for B6 and ours.

Every other piece of work (016 training, gate G, S0(b)) names the cell it is meant to move.

## 1. Problem and scope

**Question** (proposal of 22 July 2026): does an IMU-derived, spatially varying blur operator
inside an established deep-unfolded restoration algorithm improve single-image motion
deblurring, and its robustness to calibration and synchronization error, over
deterministic deconvolution and gyro-conditioned networks without an explicit operator?

**Two components.**

1. *Component 1, gyro to H.* Turn gyro rates, exposure timing and camera geometry into an
   explicit blur operator H and its exact adjoint Hᵀ.
2. *Component 2, H + blurry image to restoration.* Use an established unrolled
   algorithm, linearized ADMM as in DMBSR, with a learned/pretrained prior.

**Scope decisions, dated:**

| Date | Decision | Reason |
|---|---|---|
| 2026-09-25 | Component 2 is an *established* unrolled algorithm (DMBSR-style linearized ADMM), built from open-source code only via deepinv (BSD-3), with DMBSR as the reference design | DMBSR matches the intended design exactly, but has no license |
| 2026-09-25 | Novelty is sought in *which parameters are fitted against which objective* | The plain connection of the two components is a sensor swap (see §6) |
| 2026-09-26 | Architecture, experiments and definition of done are measured on the **public paired gyro datasets**: GyroBlur-Synth and GyroVD-Syn, plus GyroBlur-Real and GyroVD-Real (no reference) | The drone captures have no ground truth and unverified calibration, so they are a bonus |
| 2026-09-26 | **Single image, rotation only**; no translation modelling. Compare only with single-image gyro methods; on GyroVD, translation is a documented limitation, stratified | Keeps the comparison fair |
| 2026-10-14 | **RecipeNet predicts all non-fixed recipe parameters (t_d, b, dr, w)**: translation w is now modelled (planar, fronto-parallel), reversing the 26 Sep rotation-only scope for RecipeNet | User decision after the 019 §7b V1 ceiling breakdown (w is the largest part of the V1 ceiling gain) |
| 2026-09-26 | Frequency-domain (FFT) loss is a declared training ablation; PSD matching is only a diagnostic on no-reference sets; no residual-whiteness penalty | Measured model error is correlated (lag-1 acf ≈ 0.8) |
| 2026-09-26 | H must be derived **zero-shot**, from gyro, exposure and intrinsics alone, not from released fields or per-dataset analysis | Transfer to new rigs |
| 2026-10-10 | M0 is first-party unrolled HQS with 20 truncated-CG steps per iteration (supersedes the 2026-09-25 "DMBSR-style linearized ADMM via deepinv" choice); 002 Amendment 2 part 4 | A single linearized step risked a data step too weak to beat B4; deepinv cannot express σ-dependent per-iteration parameters |
| 2026-10-10 | No non-physical control: B4 dropped; the primary comparison is M0 vs B6 (GyroDeblurNet) on S and V1; 002 Amendment 2 part 5a | The thesis asks for a competitive physical model, not whether physics beats a matched non-physical network |
| 2026-10-10 | Real-world images are the target; synthetic sets are the baseline (002 Amendment 2 part 6) | User: "the interesting cases of course are the real data" |
| 2026-10-10 | H correction is a per-image fit (015 F) with no training data; the learned residual operator (016) is not authorized. The 2026-09-26 zero-shot-H rule stands | User decision |
| 2026-10-10 | GyroVD-Syn train: only the 015 §4a streamed subset now (video IDs recorded and excluded from any future training set); full download decided after gate G | User decision |
| 2026-10-10 | A real capture with a sharp reference and gyro will be made (RealBlur-style), reversing the 2026-09-26 "no rig captures" decision; needs its own capture protocol | User decision |
| 2026-10-10 | No gyro-off image-only arm | User decision |
| 2026-10-10 | M0 training shelved. Baseline = frozen off-the-shelf pipeline (DPIR + analytic H); research method = a network generating H's full recipe from the IMU, with its own curriculum (Protocol 016, POC on existing data first). Reverses the 2026-09-26 zero-shot-H rule and part 6b's "016 not authorized" | User decision |
| 2026-10-10 | Long runs (gate G, S0) wait for the user's go-ahead; rapid smoke tests only until then | User decision |

## 2. Current pipeline

**Component 1 — `geometry.exposure_homographies` plus `operator.MotionBlur`.**

Inputs:
- gyro rates and timestamps;
- exposure start and end, on the same clock;
- intrinsics K and image size;
- calibration, which defaults to ideal: `camera_from_imu`, and the 7-vector
  `[t_d, b_x, b_y, b_z, δr_x, δr_y, δr_z]`, all differentiable.

Processing:
- rates are piecewise linear between all samples;
- each real sample interval is integrated with an SO(3) trapezoid exp map (Rodrigues);
- the rotation is evaluated directly at N uniform exposure times, referenced to the midpoint;
- H_j = K·R_refᵀ·R(t_j)·K⁻¹ with trapezoid weights;
- `MotionBlur` averages the bilinear warps, with an exact scatter adjoint and a full-exposure
  valid mask.

N comes from `geometry.pose_count`: the 95th-percentile pixel path at 2 px spacing, odd,
with at least 9 poses.

Built-in assumptions:
- global shutter;
- box exposure profile;
- rotation only, static scene;
- pinhole camera, no distortion or optics PSF;
- linear radiometry.

**Data term, on GyroBlur-Synth.**
- The stored PNGs are *linear* RGB (the RSBlur convention in the vendored `train.py`), so H
  is applied to the stored values.
- Light-source regions (`sat_mask` > 0) are excluded from the data term.
- Training inputs get GyroDeblurNet's saturation and camera-RAW Poisson–Gaussian noise
  synthesis (`rsblur.py`, steps 1–8 of `train.py`). Test `avg_blur` already contains the
  saturation.
- The data-term noise σ ≈ 0.0198 (§4.3).
- Real CRF-encoded frames (GyroVD-Real, GyroBlur-Real, drone) must be linearised first.

**Component 2 (planned).** deepinv unrolled linearized ADMM with a DRUNet-initialised prior,
with our H as a custom linear physics. The current fixed comparators are DPIR (`pnp.py` +
`drunet.py`, frozen DRUNet) and deterministic Tikhonov/TV (`baselines.py`, B2).

**Reference networks.** GyroDeblurNet is reproduced (`gyrodeblur.py`, `published_run.py`) and
its generator is vendored (`motion_field.py`), used only as the "old H" comparison.

## 3. Datasets

| Set | On disk | Notes |
|---|---|---|
| GyroBlur-Synth test | 640/640 triples, plus the released motion fields | Blur has saturation (and per the paper noise) baked in. Touched once for the D1 reproduction and once by the operator-provenance forward audit (logged; no selection). |
| GyroBlur-Synth train | 5,500 of 14,600 image triples; gyro for all 14,600 | Only **1,519 distinct gyro starting positions**, so motion is reused and splits must be grouped. The 64-case pilot is intake-verified (`reports/protocol011-training-intake-complete.json`); the other 5,436 are not yet hashed. |
| GyroBlur-Synth gyro | `gyro_{train,test}.txt`, 210 Hz; 11 samples (~48 ms) per image | Exact by construction: the blur was generated from this gyro |
| GyroVD-Syn / Real | not downloaded | CC BY 4.0. Blur averages real 240 fps frames and the gyro is recorded separately, so it has real gyro/blur mismatch. |
| GyroBlur-Real | not downloaded | Link in the vendored README; no ground truth |
| Drone (bonus) | 120113: 681 frames, 190 ms, IMU; 123513: 58/3,448 frames, 2 ms, no IMU file | Frames stored upside-down; circular lens vignette; saturated sky |

## 4. Results

Each row gives the rule commit (committed before the run) → the result commit, and the report.
"Train" means the GyroBlur-Synth training split unless stated.

### 4.1 Baselines and earlier stages

| Claim | Number | Evidence |
|---|---|---|
| GyroDeblurNet reproduced on all 640 test images | 27.2759 dB / 0.780203 SSIM, gate PASS | `reports/protocol008-full640-{reproduction-gate,original,scores.jsonl,manifest,source-ids,binding}.json` |
| All released motion fields decode to projective poses | max residual 2.127e-6 px | `reports/protocol008-full640-cmf-audit.json` |
| DPIR integration equals the upstream FFT loop on compatible fixtures | exact on the 8-stage fixture | `reports/protocol003-dpir.json` |
| Learned 8-stage penalties (IRCNN) | 40.79 dB vs shared scalar 41.19 and DPIR 43.92 (procedural) | `reports/protocol007-{learning,controls}.json` |
| Timing tolerance, 4 natural images | +1 ms costs 1.5–2.2 dB; +5 ms costs 10–11 dB | `reports/protocol012-{natural-feasibility,matched-gate}.json` |
| Structured calibration covariance (M3) | −2.234 dB [−2.850, −1.618] vs the diagonal arm; diagonal 46.93 vs none 46.55 | `reports/protocol014-{uncertainty-comparison.json,scores.jsonl}` |
| CG budget evidence (procedural, no zero-weight mask) | 243 solves, 81 per budget: cap 100 fails 9, caps 300 and 1000 fail 0; full-image cap 300 converges 72/72. On 9 small dense reference problems at cap 300, Jacobi preconditioning *raised* mean iterations (30.56 → 45.78) | `reports/protocol009-first-stage.json`, `reports/protocol009-full-image-cap300.json` |

### 4.2 Error sources in H

| Claim | Number | Evidence |
|---|---|---|
| H error budget (injected at rig magnitude, forward-floor increase, mean) | translation 15 px +184 %, timing 5 ms +76 %, translation 5 px +73 %, bias +32 %, focal +1 % +30 %, timing 2 ms +26 %, extrinsic 1° +25 %, timing 1 ms +15 %, principal point +9 %, gyro white noise +5 % | `fdbaf43` → `13f6437`, `reports/error-budget.json` |
| A regime classifier cannot choose a better H | oracle headroom 0.52 % [0.29, 0.77]; spline vs slerp split 52/48; top acceleration decile split 3/3, no consistent winner | `e4fc7ae` → `b1f7713`, `reports/regime-headroom.json` |
| Released motion field vs gyro-generated H (test split, forward only) | H_cmf worse by 12.2 % [6.9, 17.5]; non-material by rule | `reports/operator-provenance.json` |

### 4.3 Rebuilding H (Component 1)

| Claim | Number | Evidence |
|---|---|---|
| Our SO(3) path vs the released generator, same pose count | forward floor ratio **0.743** [0.666, 0.819]; wins 92.5 % of 40 cases; optimum by mean ratio at t_d = 0 ms (win share 97.5 % at −2.4 ms); wrong rate sign doubles the floor | `15877cc` → `11c16db`, `reports/path-alignment.json` |
| The gain is the integration rule | ratio 0.723 [0.643, 0.797]; stream context exactly neutral. The released generator's left-point rule samples ≈3 ms early, and our path shifted by ≈−3 ms matches it | `4cec96b` → `f4e7790`, `reports/forward-ablation.json`; reading corrected in `df7cac4` |
| **The released code is not the dataset's generator** | follows from the two rows above | — |
| Zero-shot pose count | p95 rule 0.9971× [0.9955, 0.9983] of the borrowed count; mean N 36.8 vs 32.2 | `dee756f` → `78bbc46`, `reports/zero-shot-count.json` |
| Data-term σ with realistic noise (train, light sources excluded, medians) | model floor 0.0086, noise alone 0.0155, total **0.0198** (≈5/255); noise is 71 % of the variance. With light sources included: 0.035 (p90 0.107) | `63c391e` → `118cde6`, `reports/sigma-noisy.json` |
| **The better H carries into restoration** (DPIR with *grayscale* DRUNet on luma, 16 train cases, per-case oracle noise σ, same in both arms; not comparable with colour-DPIR results under 002 Amendment 2 part 3) | **+0.91 dB** [0.51, 1.35], 15/16 positive; SSIM +0.058 [0.035, 0.086], 16/16. The verdict is UNDERPOWERED by the committed 0.1 dB half-width rule. The ruled supplementary reading is "direction established, magnitude imprecise". On the 11 cases where both arms converged: +1.18 dB [0.65, 1.71] | `10e8fad` → `9995c7a`, `476d17d`; `reports/h-restoration-check.json` |
| **CG non-convergence fixed by a 300-step cap** (5 lowest-σ train cases, new H, DPIR) | at cap 100 all 5 failures sit in stage 1 (ρ ≈ 9.7e-4). At cap 300 all 40 solves converge: stage 1 needs 102–121 iterations, and total cost rises 1–6 %. PSNR is identical to 3 decimals, so the earlier cap-100 results are unaffected. Jacobi and a ρ floor are not needed. `pnp.restore_pnp` now defaults to 300 | `ad9c788` → `b1bedde`, `reports/cg-cap-check.json` |
| Zero-shot camera–IMU axes (blind, 20 train frames) | CONFUSED by rule. Identified only when POOLED over frames: per-frame accuracy is 0.30 (J) / 0.50 (S) over 20 frames. The axis permutation wins the pooled score (margin 7.2 in log J); the rate sign ties (0.015), because a sign flip is a time reversal, a point-reflected kernel. So axes are recoverable blind up to the global rate sign | `ae66ce4` → `069398e`, `reports/blind-axes.json` |

### 4.4 Drone data (bonus)

| Claim | Number | Evidence |
|---|---|---|
| Constant gyro bias | (0.0065, −0.0075, 0.0088) rad/s, identical at both static ends; ≈6 px of false motion per 200 ms | `reports/axis-timing-gate/run4-all.json` (`gyro_bias_rad_s`, `static_std_rad_s`) |
| Axis/timing registration gate | INCONCLUSIVE; the stop rule was applied. The zero-motion null is 1.6 px against 86–133 px predicted: phase correlation is blind under 75–500 px blur. This is the measured "features fail under heavy blur" motivation | `reports/axis-timing-gate/run4-{all,filtered}.json` |
| Drone axis mapping | NOT established. The run-3 candidate (camera x = −IMU x, y = +IMU y) was an artefact of the static-pair-dominated median; run 4 is inconclusive and its time halves disagree | `reports/axis-timing-gate/run4-all.json` |
| The version_0 manual frame filter | keeps low angular acceleration (rms dω/dt median 1.8 vs 45.8 rad/s²; 7.7 rad/s² reproduces 145/159). Descriptive only; never an evaluation subset | computed in session; not a committed report |
| Earlier smoke runs | capture 120113 DPIR smoke passed; capture 123513 intake snapshot | `reports/capture120113-smoke.json`, `reports/capture123513-intake-snapshot.json` |

### 4.x 019 S-fair track (dev 150; B6-fair input; details in docs/019-hypernet-draft.md §10c–§13)

**Label:** every S number below used the dataset's **oracle sat_mask** in the data term. B6 does not
get it. An input-derived mask (y ≥ 0.98, 7×7) costs −0.51 dB [−0.77, −0.26] on R2a+unshift (420e6a9),
so the honest method baseline is ≈ 22.8 dB, ≈ −3.5 dB vs B6 on the 14 pairs, pending the measured
baseline arm in §13.

| Model (oracle sat_mask) | FAIR PSNR (150) | vs B6-FAIR (14 pairs) | Commit |
|---|---|---|---|
| 018 A7 (DRUNet fine-tuned) | 22.36 | −3.93 | §10c |
| R1 (S-fair robustness fine-tune) | 22.40 | −3.88 | e60bfa4 |
| R2a (256² crops, from R1) | 22.75 | −3.44 | 6b0cfc5 |
| R2a + unshift (deterministic centre-shift removal) | 23.33 | −2.98 | 6b0cfc5 |

H's S arm is closed: the remaining motion error is per-case gyro noise (LOO constant recipe +0.02;
6b8da7c).

### 4.y 019 training-free track (§18–§22; S = 50 smoke-dev ids, R = GyroBlur-Real 20 monitor scenes)

Pretrained DRUNet, DPIR (full CG solve), own H on R / B6-fair field on S, light_y mask.

| Setup | S50 PSNR / SSIM | R20 TopIQ ↑ | R20 NIQE ↓ | R20 reblur ↓ | Commit |
|---|---|---|---|---|---|
| pretrained, linear | 20.26 / 0.558 | 0.3374 | 4.721 | 0.0139 | §19b |
| **pretrained + gamma wrap (gB), adopted** | **21.91 / 0.609** | **0.3739** | 4.795 | **0.0103** | 9862e14 |
| S-fine-tuned A (unrolled) | 23.89 / 0.687 | 0.237 (§18) | 5.13 (§18) | 0.034 (§18) | §18 |
| B6 (GyroDeblurNet) | 26.83 / 0.766 (trained on these dev ids) | 0.3339 | 4.635 | 0.0224 | §19b |

- gB − linear on S50: +1.65 dB [+1.14, +2.22], 42/50. Per-pixel σ map (gC) rejected; spatial σ
  oracle D − E < 0.3 dB → per-pixel σ predictor dropped (clean negative). Scalar σ headroom after gB
  ≈ +0.4 dB (oracle, n = 15).
- **§21 α-sweep stopped by the user on 22 Oct 2026 before completion (f8f7eab).** Reason, verbatim:
  "stop the blend sweep. it's not supporting our claim". Partial rows (4 R20 scenes, α > 0) retained on
  the SSD at benchmarks/s21, NOT read, NOT deleted, not to be used selectively; if ever read, all are
  reported.
- **Limitation (stated wherever α = 0 is presented):** "Intermediate prior blends (0 < α < 1) were not
  evaluated. A blend may offer a better S/real trade-off than either end point. What we measured: the
  S-fine-tuned A scores 23.89 vs 21.91 for pretrained + gB on S50 dev, and hurts R20 real-image quality
  (§18)."
- α = 0 is PENDING the user's explicit confirmation of the S-loss framing. If confirmed, the S-test
  result is reported in full as a loss vs B6, never omitted from a results table.
- §22 (out-of-range pass-through on gB) running.

## 5. Negative results worth reporting

- Learned per-stage penalties do not beat one shared scalar or DPIR (§4.1).
- Structured calibration covariance (M3) is closed, at −2.234 dB (§4.1).
- Gyro-regime classification cannot choose a better H: 0.5 % headroom (§4.2).
- White gyro noise is negligible (+5 %), so *gyro* denoising is the weakest auxiliary task.
  Image denoising was not tested.
- Feature/registration-based calibration fails under heavy blur (drone zero-motion null).
- A blind axis criterion cannot recover the global rate sign from a single image.

## 6. Prior-art positioning

These are the verdicts from the checks run in this project; none is an exhaustive review.

| Idea | Closest prior work | Status |
|---|---|---|
| Established unfolding + H estimated from the image | Carbajal et al. (J-MKPD), TCI 2023; DMBSR (Laroche et al., WACV 2023); Blur2seq (Carbajal et al., arXiv 2510.20539: NN-predicted 3D rotation trajectory → differentiable projective blur → model-based restorer, end to end) | Taken; we swap in a measured H |
| Unrolled restorer with a gyro-derived operator | none found | Open, but thin (a sensor swap) |
| Calibration from the blurry image | Hu et al. CVPR 2016: single image, online time delay + rotation centre only (intrinsics pre-calibrated, no bias), then image-based PSF refinement scored by light streaks/edge patches and a hand-crafted prior; Park & Levoy CVPR 2014: multi-shot joint rotation centre, drift and time delay | Taken (classical). Open delta: gyro-only, heavy blur without streaks/edges, learned unrolled prior, session pooling |
| Fitting low-dimensional operator parameters through a trained unrolled network | Gossard & Weiss, arXiv 2202.11342 | Taken (general mechanism) |
| Session-level IMU calibration from cross-frame consistency | Park & Levoy CVPR 2014 (multi-shot, closest); Karpenko et al. 2011 / Gyroflow; Ovrén & Forssén ICRA 2015; OpenVINS and VINS self-calibration | Taken; open only via a restorer under heavy blur. Hu 2016 measured per-shot delays of 10–120 ms, so a session-level t_d must be checked on GyroVD |
| Uncertainty-weighted reblur loss, IMU self-supervision | Ma, Luo, Li, JVCIR 2026 (104812) | Concept taken. Cite its concepts, not its numbers: they are internally inconsistent. |
| IMU blur-regime classification | airborne IMU blur detection; PROBE (arXiv 1708.00174); gyro key-frame patents | Established |
| Iterative flow on restored frames | Kim & Lee CVPR 2015; Pan et al. CVPR 2020 | Taken; out of scope (translation) |
| Plane + parallax translation blur | Joshi 2010; Hu et al. CVPR 2014 (no IMU); Xu & Jia 2012 | Classical; out of scope |
| Single-image IMU translation and depth | Hu et al. CVPR 2016: accelerometer double integration, per-tile PDAF depth, fronto-parallel homography C(R + T[0,0,1]/d)C⁻¹; Joshi 2010 (single depth) | Taken. Open only as gyro-only translation fitted from the image under heavy blur (Hu's stated failure case) |
| Camera rotational and translational velocity from one blurry image, no IMU | Chen & Clark, "Image as an IMU", ICCV 2025 (arXiv 2503.17358) | Competitor/initialiser for a translation term; needs a baseline or ablation |
| Dense blur trajectory from one image | MoTDiff (arXiv 2510.26173) | Cite; low threat (no IMU, no calibration) |
| Single-image smartphone gyro deblurring, rolling shutter | Šindelář, Šroubek, Milanfar, CVPRW 2014 | Classical; cite |
| Training with synthetic calibration error | DeepGyro (Mustaniemi et al., WACV 2019): timing and gyro-scale perturbations; GyroDeblurNet: rotation-centre error and gyro noise | Taken; contrast is explicit fitted calibration vs robustness training |
| Bias vs translation identifiability | per frame, constant bias f·b·τ and lateral velocity f·v·τ/d give near-identical uniform drift | Constraint, not prior art: fit bias/δr/t_d per session and translation per frame |
| Universal inverse filter over a kernel gallery (D³) | ensemble Wiener filter; NSSR-DIL BMVC 2024; Polyblur | Re-derivation; not usable for motion blur |
| Optics × motion transfer-function cascade | Hadar, Dror, Kopeika (SPIE 1991; Opt. Eng. 1992, 1994) | Textbook; cite it as a fidelity step |

## 7. Open blockers and next steps

1. ~~**CG non-convergence.**~~ **Resolved** (§4.3). All failures were stage 1 of the lowest-σ
   cases, as predicted. A 300-step cap converges every solve, with unchanged PSNR, at 1–6 % extra
   cost; that is now the `restore_pnp` default. Protocol 002's converged-solve requirement is met.
2. **Protocol 002 amendment.** *Amendment 1 committed* (Freeze A part 1, tag `freeze-A1-002`).
   It fixes scope, the forward model, the methods (M0, M0-F, B2, B4, DPIR, B0, B6), the blind-σ
   policy, CG cap 300, model selection, seeds, grouping (union of gyro position and scene
   block), the primary hypothesis on the official test sets, and the tolerance curves.
   Amendment 2, before training, must fix:
   - whether V1 is co-primary (before any V1 output);
   - compute and budget;
   - the hashed manifest and groups;
   - hyperparameters, the FFT weight and the B2 grid;
   - the blind-σ dev check.
3. **Data.** Hash-verify the 5,500 GyroBlur-Synth train triples and group them by motion
   (1,519 starting positions). Download GyroVD-Syn/Real and GyroBlur-Real (approval pending).
4. **H extensions**, judged on GyroVD, where the blur is independent of the gyro:
   - timing from recorded exposure timestamps plus a fitted t_d;
   - bias;
   - calibrated K with lens distortion;
   - rolling-shutter row timing;
   - a denser pose count (the upstream synthesis used ~80 poses).
5. **Novelty line** (§6): calibration fitted *through* the restorer (t_d, bias, δr) under
   heavy blur, where feature methods fail. It needs identifiability analysis, Hu 2016 and
   Gossard–Weiss baselines, and GyroVD's real mismatch.
6. **Robustness rows.**
   - repeat the old-vs-new H check with IRCNN;
   - add the M2-gyro diagonal weighting arm (propagated calibration variance) inside the
     elementwise data step.
7. Compute for retraining GyroDeblurNet on GyroVD-Syn (the B6 reproduction there) is unresolved.

## 8. Licensing summary

See [licensing.md](licensing.md) for the full record.
- GyroDeblurNet code, weights and RSBlur matrices have no license; they're used verbatim
  under the user's academic-use decision.
- DPIR/KAIR (DRUNet, IRCNN weights) is MIT.
- deepinv is BSD-3.
- DMBSR, J-MKPD, Blur2seq and GyroDVD code have no license: cite, don't copy.
- GyroVD, RealBlur and RSBlur datasets are CC BY 4.0.

## 9. History

- The pre-registered protocols are all kept in [protocols/](../protocols/README.md). The
  live ones are 002 (primary hypothesis; amendment pending), 008 (reproduction) and 014
  (closed M3).
- The original plan (`THESIS_PROJECT_PLAN.md`, outside the repository, 13 September) is
  historical and superseded twice. `version_0/` is historical, has unresolved provenance,
  and is outside version control.
- Superseded analyses (pose-density sweeps, the discrepancy-principle σ sweep, the spacing
  selection, the status write-up, the midway summary) are in git at
  `pre-cleanup-2026-09-26`. Their conclusions that still matter are restated above. One
  still-useful number from them is the pose-density knee on the old H: 4 px spacing gave
  82 % and 3 px gave 96 % of the total reduction.
- Source paths and hashes recorded inside kept reports, and references in the immutable
  protocols (e.g. `docs/audit-2026-09-13.md` in Protocol 002), resolve at tag
  `pre-cleanup-2026-09-26`.

### 7 November 2026 — operator sampling pilot (§58)

Two real monitor crops, four spatial/temporal sampling arms, one/eight-stage
DPIR: all 72 CG solves converged. No clear visual repair of the large artifacts;
no promotion. This tests the old gallery restorer, not the trained full chain.
Crop/full-frame differences are retained as a limitation. Results and numerical
checks: [sampling diagnostic](../reports/s58-sampling-results.json).

### 7 November 2026 — displacement trust and spatial inversion (§59)

Added pixel-unit trajectory/exposure penalties and a matrix-free spatial Wiener
special case. Matched 32-step operator-only training reduced development
geometric/exposure squared costs by 8.37%/19.51%, but PSNR changed −0.00245 dB
versus control: no promotion. Two real crop inversion sweeps expose strong
noise/ringing amplification at weak regularization; small reblur error alone
is not evidence of a correct operator. See [pilot](../reports/s59-displacement-results.json)
and [inversions](../reports/s59-wiener.json). No trained real-image gain or
held-out benchmark result is claimed.

### 7 November 2026 — naive global histogram PSF (§60)

One displacement-histogram kernel per full frame, tested with fixed DRUNet
restoration, separate frozen refiner and Wiener inversion on 027/063. All 56
solves converged; ripples/noisy oscillations and structural distortions remain
in the inspected crops. Exact pixel-bin controls do not change that conclusion.
Spatial variation is not necessary for these failure modes. See the
[retained global-PSF comparison](../reports/s60-histogram.json).

### 7 November 2026 — matched strong-ringing regions (§61)

Scenes 002/053/089 retain pronounced bands/halos with varying H, the same
local subpixel trajectory frozen across the image, and a global histogram PSF.
All 126 CG solves converged. Artifacts also precede DRUNet/refiner. Spatial
variation is not necessary; shared operator mismatch and inverse conditioning
remain possible. No real GT or benchmark gain claimed.
See [matched comparison](../reports/s61-ringing-operators.json).

### 7 November 2026 — spectral operator supervision (§62)

Implemented directional patch PSD and direct forward-image supervision for
RecipeNet/operator PMA, freezing the rest of the chain. Both 32- and 512-update
controlled pilots failed the accuracy gate: 512-step PSD training increased
development trajectory RMSE 2.3572→2.3782 px and reduced PSNR by 0.0595 dB.
Spectral-only gradients and checkpoint reloads verified; no candidate promoted.
See [retained extended comparison](../reports/s62-extended-operator-spectrum.json).

### 7 November 2026 — exact-render PSD control (§63)

Continued with exact-render supervision targets and independent random-probe
operator comparisons. Matched-target PSD improves probe operator error by only
0.087% (5/8 development cases) versus initialization; restored PSNR still drops
0.0096 dB. It modestly beats pixel-only training, but does not establish useful
operator accuracy or real-image improvement. No weights promoted. See
[matched control](../reports/s63-operator-spectrum.json) and
[texture-independent probes](../reports/s63-operator-probes.json).

### 7 November 2026 — direct per-record fitting (§64)

Direct physical-parameter fitting bypassing RecipeNet recovers accurate
reference operators: pixel+PSD reduces mean random-probe error by 92.86%
on matched targets (8/8), and improves frozen-restorer PSNR by mean +0.9243 /
median +0.4441 dB (6/8). Observed-target fits reduce operator error less; PSD
and extra exposure freedom can trade fitting error against reference accuracy.
Two pivot targets exceed the current head bounds; widening alone is a modest
fix. These use sharp GT and cannot be deployed as real-image calibration.
80 completed solves converge; one MPS allocation failure retained and remaining
23 evaluations resumed in fresh processes without operator/tolerance changes.
See [full direct-fit results](../reports/s64-direct-operator.json).

### 7 November 2026 — strong ringing remains (§65)

User correctly noted persistent strong-blur ripples after §64. Exact-render
controls on 2515/3568 show that the fixed one-stage chain can retain artifacts
even with matched noiseless observations. Weak Wiener inversion recovers more
detail in the clean car example but amplifies sigma0.005 noise strongly.
Operator correction alone does not establish a ringing solution; inverse
regularization and observation mismatch/data coverage remain separate issues.
All 24 solves converge. See [strong-blur controls](../reports/s65-strong-blur.json).

### 7 November 2026 — actual stored-pair forward gate (§66)

User correctly requested per-channel/pixel HX=Y before further inverse changes.
Audited original sharp/avg_blur PNG pairs independently from augmented cached Y.
Clean gyro R1 with81 samples gives central192 RGB RMSE0.00226–0.00267 on5/8,
but0.04091/0.07736/0.08184 on3699/3568/3873. Structured object-region residuals
remain. Five cases have positive≈0.00196 bias consistent with truncation-scale
quantization; encoding hypotheses do not produce universal exact pixel equality.
No exact stored-pair forward gate passed. Independent explicit dense25-row
matmul on2515/3568 matches float64 operator to1.45e-15. Recent self-render
equality is by construction, not independent forward-model fidelity evidence.
See [pixel/channel audit](../reports/s66-forward-pixels.json).

### 7 November 2026 — reusable forward attribution (§67)

Saved eight development cases in `../artifacts/forward-attribution-v1/` with
tensor-only RGB inputs/targets, four complete operators, all masks/predictions,
ordered float64 processing increments, noise moments, source snapshots/hashes
and a standalone checksum-verified loader. No further training or inversion.

All8 cached observations replay **bit-for-bit** using original full-frame blur,
saturation, seeded RSBlur synthesis and fp16 storage. Camera-only fidelity is
separate: background candidates pass a loose quantization screen in5/8; only2/8
whole eligible regions pass. No exact stored-pair equality is established.
3873/3568 concentrate99.984%/99.878% of camera residual energy in broad review
regions;3699 concentrates98.062% in foreground plus uncertainty band. These are
non-blind coarse annotations, not independent motion GT. Full-frame context
exposes incomplete masks, including a television outside crop3974 blurring into
it. Initial failed screens remain unchanged. More temporal samples or fixed
±0.5ms timing changes do not remove these structured source discrepancies.

Known augmentation saturation is substantial on3568 (increment RMS0.14846),
while seeded noise RMS0.02135–0.04984 agrees with eight-draw Monte Carlo moments.
Those later effects cannot explain original avg_blur mismatch. Do not force
camera geometry to fit source foreground or random noise. See
[measurements](../reports/s67-forward-attribution.json) and
[interpretation](../reports/s67-forward-attribution-findings.json).

### 7 November 2026 — fixed-H iterative inverse controls (§68)

Completed all8 reused development cases with exact matched clean and sigma0.005
Gaussian-noisy observations, four frozen CG→DRUNet schedules,224/224 converged
inner CG solves. RecipeNet, both PMAs, learned schedule predictor, GDN and refiner
are disabled. The original-start1 baseline is retained separately from terminal-
matched1/4/8, avoiding a misleading weak single-stage-only comparison.

Mean unclipped linear-RGB PSNR: original-start1=29.184/28.192 dB clean/noisy;
4-stage=30.005/30.628;8-stage=30.452/30.969. Eight stages improve original-start1
on8/8 in both conditions, mean+1.268/+2.777 dB. Gain beyond4 is+0.448/+0.341 dB.
Both multi-stage schedules pass the registered numerical development gate.
Visual acceptance is not established: clean truck3568 retains repeated diagonal
foliage, and noisy3873 has moiré/colour texture with flat Laplacian error1.53×
original-start1. Preserve these as failures despite mean PSNR improvements.

The result supports an iterative diagnostic reference, not a ringing-free
restorer or real-image superiority. The old real gallery already used8-stage
DPIR; more stages alone cannot explain or fix its persistent real artifacts.
No real held-out/CBSD68 access, training or production model promotion.
Reusable inputs, all raw/denoised stages, masks, convergence, source hashes,
offline stage curves and gallery: `../artifacts/fixed-h-stage-comparison-v1/`.
See [measurements](../reports/s68-fixed-h-results.json).

Secondary CPU float64 first-step checks converge at rtol1e-10, with correction
RMS0.000766 on clean3568 and0.001521 on noisy3873. The latter **fails** its
predeclared0.001 screen; retain this sensitivity. Raw PSNR changes+0.0458/−0.0030
dB. These are sampled data steps, not full CPU/MPS pipeline parity. See
[precision diagnostic](../reports/s68-cpu-precision-check.json).

### 8 November 2026 — accuracy/regularization follow-up (§69)

Completed17 eight-stage runs (136/136 converged CG solves) on3568/3873, clean
and noisy matched inputs. Tightening rtol1e-5→1e-6 changes final PSNR by−0.00456
to+0.04270dB; visible artifacts largely remain. A repeated loose run differs
by only−0.000046dB. No camera H, observations, masks or weights change.

Freeze actual MPS float32 interpolation coefficients, then evaluate that same
matrix in CPU float64 at rtol1e-10. This removes S68's interpolation confound.
Tight first-step correction RMS0.0002418/0.0004257 passes the unchanged0.001
screen on both checks, versus loose0.0007658/0.0015214. No full backend parity claim.

All3 regularization variants fail at least one preset gate: rho-floor0.001
halves noisy-airplane flat Laplacian error but costs too much PSNR elsewhere;
sigma-floor0.015 does not sufficiently reduce the two target artifacts; both
trades texture for suppression and fails guards. Promote none. Saved gallery,
actual stencils, CPU references and all stages:
`../artifacts/fixed-h-regularization-v1/`. See
[results](../reports/s69-fixed-h-results.json) and
[fixed-matrix precision checks](../reports/s69-fixed-matrix-precision.json).
User explicitly authorized the real-development comparison afterward; its
reference remains the tighter unmodified8-stage path, not a failed floor variant.

### 8 November 2026 — real-development comparison (§70)

Completed all20 existing monitor frames at full1000x760,160/160 converged CG
solves. Current tighter8-stage reference is effectively unchanged from old8:
mean absolute encoded difference0.00352 on0–255 scale. TopIQ0.373939 vs cached
GDN0.333927 (13/20); corrected NIQE-MATLAB4.794517 vs4.634768 (7/20).
Strong-blur repeated edges remain severe; no superiority claim. Old pipeline
already used8 stages. RecipeNet/PMA/refiner disabled; no training, real sharp GT,
real PSNR, sealed69 or CBSD68 evaluation.

Found inherited S50 scorer parameter mismatch: niqe_matlab was explicitly given
standard NIQE parameters. Preserve initial measurements; recompute only NIQE
using cached default MATLAB parameters. Corrected old outputs reproduce historical
gallery scores exactly. See `metric-correction.json`, retained original scores,
and visual-review.md in `../artifacts/real-development-stages-v1/`.
[Paired measurements](../reports/s70-real-development-results.json).
