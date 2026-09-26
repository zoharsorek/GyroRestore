# Research roadmap

The current baseline is GyroDeblurNet motion construction plus frozen IRCNN/HQS, with
DPIR as a comparison. The [results page](results.md) is the current evidence summary.
Historical decisions are indexed in the [documentation guide](README.md).

| Stage | Current state | Acceptance before proceeding |
|---|---|---|
| Published component integration | Complete for the declared adapters | Preserve upstream hashes, numerical parity and exact-adjoint tests |
| Parameter-only MPS pilot | Complete; learned schedule loses to shared tuning and DPIR | Retain all controls and the negative result |
| Public paired-data training | Pending; 64-case intake and exploratory diagnostics complete | Audit scene/motion groups; freeze manifests, objective, tuning budget and evaluation rules under Protocol 002 |
| Full published benchmark reproduction | Complete: 640 cases, 27.2759 dB / 0.780203 SSIM, gate passed | Named complete benchmark, original preprocessing, checkpoint provenance, all IDs and failures retained |
| Real-camera physical validation | Pending; provisional smoke passed | Independent clock, axes, intrinsics and radiometry evidence; accepted calibration manifest |
| Novel modification | Not established; `M3` structured covariance tested and rejected under Protocol 014. `M4` and `M5` untested, not rejected | State a falsifiable hypothesis and compare against fixed/shared/learned IRCNN and DPIR under declared compute budgets |
| Near-SOTA evaluation | Not established | Freeze methods before final evaluation; use eligible benchmarks, independent groups and the prospective statistical comparison |

The [completed validation stage](completed-validation-stage.md) records the full benchmark
and controlled mismatch findings. Next, follow the [paired-data strategy](paired-to-real-strategy.md) and
[Protocol 002](../protocols/002-data-and-benchmarks.md). Do not use the previously inspected
public test sample for training. The unpaired SSD captures measure deployment behavior
and reblur consistency; they cannot supply sharp-reference PSNR/SSIM.

Structured calibration uncertainty — Protocol 002's `M3` — has now been tested under
[Protocol 014](../protocols/014-uncertainty-comparison-respecification.md) in the regime most
favourable to it and lost by 2.234 dB, failing both frozen margins. That protocol committed
in advance that a loss there is stronger evidence against the mechanism than the earlier
result, so **`M3` is closed rather than pending**, and retaining the simpler calibrated system
is the prescribed response to this outcome rather than a concession to it. Learning scalar
parameters alone is existing prior art; the pilot did not show separate stage penalties beat
shared tuning.

What is closed is `M3`, not uncertainty modelling as a family. Protocol 002 names two further
arms that Protocol 014 did not run: `M4`, learned pixelwise confidence with a normalized
likelihood and bounded scale, and `M5`, bounded nuisance-parameter fitting. Both are
**untested, not rejected**. Protocol 002 requires including learned confidence and nuisance
fitting before claiming the mechanism beats those alternatives — no such claim is made here,
since the mechanism lost, so that condition is not triggered; but neither arm has been run and
the roadmap should not read as though they had.

The open lead is the observation model itself rather than its covariance form: the assumed
noise level understates measurable forward-model error by 1.4x to 6.0x on every training case
measured, and that residual is correlated rather than white. Choose the next experiment's
metrics and budget before implementing it.

## Open idea: accelerometer and translation in Component 1

Added 25 September 2026; not yet a protocol. Component 1 models all three rotation axes
(`K R K⁻¹`) and ignores translation. Accelerometer data is read (`data.py`) but unused.
For drone imagery forward flight can blur as much as rotation, so consider extending the operator.

- Translation during an exposure is `v₀·t + ∬(R·a + g)`. The accelerometer gives only the
  second term, the in-exposure path shape, which is well conditioned over ~190 ms. It cannot
  give `v₀`, which dominates at flight speed. Do not dead-reckon position from the accelerometer.
- For a nadir camera over roughly planar ground the motion stays a homography,
  `K (R + t nᵀ/Z) K⁻¹`, so only `v₀/Z` (about 3 numbers per frame) is needed. Candidate
  sources: flight telemetry (GPS/flight-controller velocity ÷ altitude), gyro-compensated
  optical flow between frames (as GyroDVD, CVPR 2026), or a reblur fit inside the unrolled
  loop alongside the timing-offset and bias nuisances.
- Rough scale from capture 120113 (722 windows of 190 ms): rotational smear has median
  75 px and p95 502 px. The accelerometer's in-exposure displacement has median 1.9 mm and
  p95 15 mm. That is ≈0.1–0.7 px at 50 m and ≈4–35 px at 1 m; these are upper bounds, since
  gravity rotation leaks into them.
- Before building: confirm airborne captures with velocity/altitude logs exist, and check
  whether the gyro-only reblur residual on them shows a uniform directional smear.
  GyroBlur-Synth is rotation-only, so it cannot test this; use own data or GyroVD.
- Prior art for estimating `v₀/Z` inside an unrolled restorer is unchecked.

## Open idea: Bayesian Optimization as a tuning tool

Added 25 September 2026; this is a tool choice, not a contribution. BO suits objectives that are
expensive, low-dimensional (≲20 parameters), noisy, and gradient-free or multimodal.

- **Use it for** expensive settings currently searched by hand-committed grids: the σ scale
  `c`, pose spacing, iteration count, and training hyperparameters. The σ discrepancy
  sweep and spacing selection each took days of grid runs and still bracketed rather than
  located their optima. Pre-register the objective, search ranges and evaluation budget, and run
  on training/development data only; the existing selection rules still apply.
- **Optional comparison arm:** test-time nuisance fitting (timing offset, gyro bias, later
  `v₀/Z`) by reblur through the unrolled restorer. Gradients are cheaper, but BO may win
  if the objective is multimodal in the timing offset (e.g. periodic drone vibration), and
  it gives an uncertainty estimate. Compare gradient, BO and grid; keep BO only if the
  objective turns out multimodal.
- **Not for** network weights (use gradients) or as the novelty claim.
- Do not confuse it with Bayesian *inference*: a posterior over the image or the
  calibration is the `M3`–`M5` uncertainty line, and `M3` already lost.
- No BO library is installed. When needed, add Optuna or BoTorch (which is PyTorch-based).
  Defer until the DMBSR-style restorer exists.

## State of the art for both components — 25 September 2026

This is from a quick literature pass, not a systematic review. Neither component has a single leaderboard.

**Component 1 — IMU to spatially varying H**

| Family | Leading work | Limits |
|---|---|---|
| Rotation-only projective model: `K R(t) K⁻¹` averaged over the exposure | [GyroDeblurNet motion field, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_Gyro-based_Neural_Single_Image_Deblurring_CVPR_2025_paper.pdf); earlier Joshi 2010, Park & Levoy 2014, Hu 2016, Tai et al. TPAMI 2011 | Rotation and static scene only; needs calibrated K, timing offset, bias and camera–IMU rotation |
| Rolling-shutter row timing | Karpenko 2011 / Gyroflow; DeepGyro 2019 | Relevant only if the Blackfly is rolling-shutter (unverified) |
| Online timing/bias/extrinsic calibration | Hu 2016, Karpenko 2011, OpenVINS | Classical or feature-based; breaks under heavy blur |
| Rotation plus translation | [GyroDVD, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Rim_Gyro-based_Deep_Video_Deblurring_CVPR_2026_paper.html): gyro plus optical flow | Video only |
| Learned gyro correction | GyroDeblurNet refinement block | Implicit; no explicit H |

Operator forms: an exact warp average (our `MotionBlur`), O'Leary product convolution
(DMBSR, deepinv `SpaceVaryingBlur`), or dense per-pixel kernels (J-MKPD). The
single-image state of the art is the GyroDeblurNet motion field; the repository reproduces
it (all 640 fields pass the geometry gate). Translation is solved only for video.

**Component 2 — H plus blurry image to restoration**

| Family | Leading work | Explicit H | Trainable |
|---|---|---|---|
| Unrolled, spatially varying | [DMBSR, WACV 2023](https://arxiv.org/abs/2204.10109); [J-MKPD restorer, TCI 2023](https://arxiv.org/abs/2308.02947) | Yes, every iteration | Yes (no license) |
| Unrolled, uniform blur | USRNet, CVPR 2020 (MIT) | Via FFT | Yes |
| Plug-and-play with denoiser | DPIR, TPAMI 2022 (MIT) | Yes | No |
| Diffusion posterior, any linear H | DPS (ICLR 2023), DiffPIR (CVPRW 2023), DAPS (CVPR 2025) | As guidance | No; slow, may hallucinate, lower PSNR |
| Kernel-field-conditioned generative | [PG-ControlNet, arXiv 2511.21043](https://arxiv.org/abs/2511.21043) | Conditioning only | Yes; not peer-reviewed |
| Gyro-conditioned network, no H | GyroDeblurNet | No | Yes; 27.28 dB on GyroBlur-Synth, reproduced |

No benchmark compares explicit-H restorers. DMBSR is the state of the art in our design
class. DPIR and DiffPIR/DAPS are the standard training-free comparators, and
[deepinv](https://github.com/deepinv/deepinv) (BSD-3) provides PnP, unrolled builders,
DiffPIR and DPS with a custom H. On the gyro benchmark the bar is GyroDeblurNet. An
explicit-H restorer may not beat it there; the thesis case rests on robustness, tolerance
curves and real drone data.

## Planned comparison: which algorithm to unfold

Added 25 September 2026. With few unfolded iterations and end-to-end training, the
splitting scheme usually matters less than the prior and the data, so a different scheme
is not a novelty. The choice matters here because H is spatially varying: there is no FFT
diagonalization, blur is heavy, and nuisances are fitted through the network.

| Scheme (example) | Per-iteration need | For this project |
|---|---|---|
| Linearized ADMM (DMBSR) | H, Hᵀ only | **Primary.** Cheap, exact nuisance gradients; weaker under heavy blur |
| HQS/ADMM with exact data solve (USRNet, DPIR; current code) | CG solve of `(HᵀH+ρI)x=b` | Best under ill-conditioning; expensive and awkward to differentiate |
| Proximal gradient / FISTA (DGUNet, CVPR 2022) | H, Hᵀ only | Simplest; needs the most iterations under heavy blur |
| Learned primal-dual (Adler & Öktem 2018) | H, Hᵀ only | Can learn the data-fidelity term; the one arm aimed at the measured correlated model error |
| Unrolled Richardson–Lucy | H, Hᵀ only | Only if the 2 ms low-light noise proves Poisson-dominated |
| Deep equilibrium (DECUN) | as HQS | Convergence guarantees; still needs the inner solve |

Plan: keep linearized ADMM as the main method. Build the comparison with deepinv (BSD-3)
unrolled builders, holding the prior, H, training data, iteration count and compute fixed.
Report PSNR/SSIM, runtime, operator calls and robustness under injected timing/bias
error. This answers the proposal's question of how different algorithmic structures handle
the same spatially varying operator. Freeze the arms and budget before running.

## Email_2 idea: IMU-uncertainty weighting — partially taken

Added 25 September 2026. Email_2 (15 Dec 2025, unpublished) proposed weighting the
cycle/reblur loss by time-domain IMU uncertainty. The closest prior art is
[Ma, Luo, Li, JVCIR 2026, 104812](https://doi.org/10.1016/j.jvcir.2026.104812), read in full:

- Reblur is 6-DoF: IMU pose plus MiDaS depth, with depth scale set heuristically by
  min-max normalization to 1–100 m. No method for the initial velocity `v₀` is stated.
- Uncertainty is learned per pixel in the image domain; a Laplace NLL weights the reblur loss.
- Time-domain IMU reliability also appears: `w_t = exp(−λΔθ_t)`, from Kalibr drift with
  λ = 0.05, but it gates cross-modal attention, not the loss.
- The restorer is feed-forward; there is no explicit H and no unrolling. Code is not released,
  so Ma is a citation, not a runnable baseline.
- Caveats: on RealBlur_J, vision-only beats the IMU model (24.51 vs 23.53 dB), and
  RealBlur_J ships no IMU data, so the provenance of their IMU input there is unclear. The
  self-collected results are no-reference only.
- Two further inconsistencies: 23.53 dB is reported both as the λ ablation on Real-Vehicle-Blur
  and as the full model on RealBlur_J, and RealBlur_J PSNR is 27.17 dB in one section but
  23.53/24.51 dB in the zero-shot table. Cite Ma for the concepts only, not its numbers.

The concept, time-domain IMU reliability in self-supervised IMU reblur, is therefore taken.
What remains is one cheap arm, "M2-gyro": propagate the systematic terms (timing offset,
bias, extrinsic) through `uncertainty.parameter_modes`, collapse with
`LowRankNoise.diagonal()` into a gradient-aware per-pixel variance, and use it as the data
weight in DMBSR's elementwise linearized-ADMM step. Compare it against none, M4 (learned,
Ma-style) and the P014 diagonal arm. White gyro noise is negligible here: it gives
0.2–0.34 px per 190 ms exposure on 120113, against ≈2.3 px per ms of timing offset.
M3 stays closed; its low-rank form would also break the closed-form data step.

## P1 step 0 outcome, gyro bias, and the version_0 filter — 25 September 2026

- **Axis/timing gate on 120113: INCONCLUSIVE, instrument frozen by the stop rule.** Runs 1–4
  and their pre-committed corrections are in `reports/axis-timing-gate/` and
  `examples/axis_timing_gate.py`. On the 86 informative pairs (gyro motion ≥ 10 px), every
  mapping and the shuffled control scored 33–36 px. The zero-motion null is only 1.6 px,
  against a median 86–133 px of predicted motion. So phase correlation is blind under
  75–500 px blur. This is the P1(b) result: feature/registration methods fail under
  heavy blur, now measured.
- **Gyro bias, established:** (0.0065, −0.0075, 0.0088) rad/s, identical in the static
  stretches at both ends of 120113. That is ≈6 px of false motion per 200 ms. Subtract it
  before building any operator; version_0 kernels did not.
- **The version_0 manual filter** (`imu_yost_aligned_filtered.csv`, 91 of 159 frames) keeps
  low angular-acceleration frames: rms dω/dt median 1.8 vs 45.8 rad/s². A 7.7 rad/s²
  threshold reproduces 145/159. That number is *descriptive*, fitted to the manual choice,
  not a selection rule. The subset is the worst place to test timing identifiability,
  which enters through dω/dt, and must never be an evaluation subset.
- **Next: a calibration capture**, to settle axes, signs and timing independently.
  - Distant textured scene, 10 s static at each end (for bias).
  - Per-axis rotations of a few seconds each, at short exposure (2–8 ms), then repeated at 190 ms.
  - An LED flash visible in frame at start and end.
  - Score it with the zero-motion null alongside.

## Gyro regime classification (Component 1 infrastructure)

A rule-based, IMU-only class per exposure: static, near-constant rate, high angular
acceleration, vibration (spectral, on the 2 kHz stream; vibration faster than about
1/T averages within the exposure), and saturation/gap (from the Yost range and timestamp
gaps). This is established practice, not a contribution: airborne IMU blur detection,
PROBE (arXiv 1708.00174), gyro key-frame selection patents, Mustaniemi ICPR 2018.

- **Use 1:** choose informative frames (high dω/dt) for timing/bias fitting. This is
  legitimate experimental design; validity comes from the independent reference. Report
  the fitting set's dω/dt distribution.
- **Use 2:** flag frames where rotation-only H is unreliable. The flag is fixed before any
  restoration outcome and used for stratification or reported abstention, never silent dropping.
- **Evaluation** always reports all frames plus a per-class breakdown. Abstention coverage
  goes next to quality in the headline.
- Class thresholds come from physical criteria (e.g. the dω/dt at which the blur path
  departs from linear by > 1 px over the exposure) and are frozen before scoring.
- A learned restorability predictor (IMU features → ΔPSNR) looks open but narrow, with
  synthetic-only labels. Skipped for now.

## H error budget and what it implies — 25 September 2026

`examples/error_budget.py` (rule `fdbaf43`, result `13f6437`, `reports/error-budget.json`).
Forty training pairs, V1 operator, each error injected at rig magnitude. The table gives the
mean relative forward-floor increase, with the median in brackets:

| Source | Increase | Source | Increase |
|---|---|---|---|
| translation smear 15 px | +184 % (120 %) | timing 2 ms | +26 % (6 %) |
| timing 5 ms | +76 % (24 %) | extrinsic 1° | +25 % (6 %) |
| translation smear 5 px | +73 % (39 %) | timing 1 ms | +15 % (2 %) |
| raw bias 0.013 rad/s | +32 % (10 %) | principal point 10 px | +9 % (3 %) |
| focal +1 % | +30 % (10 %) | gyro white noise | +5 % (1.7 %) |

The ranking reflects the chosen magnitudes. Synthetic exposures are ~48 ms against the
rig's 190 ms, so rotation-driven costs on the rig are larger. The 1 % margin did not discriminate.

- **Gyro** denoising is negligible. Image denoising was not tested here.
- **Offline calibration, not a learning task:** intrinsics K (checkerboard), the camera–IMU
  rotation (per-axis capture), and bias (static stretch; already subtracted, so the raw-
  bias row overstates it).
- **Worth an estimator inside the method:** the timing offset if it varies per session or
  jitters, residual bias drift, and translation (`v₀`, Z per frame).
- The translation rows are a uniform x-smear, a magnitude bound only. Real translation
  blur on the oblique multi-depth scene is depth-dependent, and large only at 90/190 ms.

## Gyro-vs-image kernel disagreement as a reliability map

No exact prior art (about 3 searches). Neighbours: GyroFlow (ICCV 2021), Image as an IMU
(arXiv 2503.17358), Fang et al. CVPR 2023, and SelfVIO for cross-modal self-supervision.
Do not train the image estimator on gyro-H pseudo-labels: it would inherit the gyro's
errors and ignore translation, which gyro-H misses by construction. Instead:

1. Train the image→kernel estimator on synthetic ground truth, independent of the rig gyro.
   J-MKPD is unlicensed, so use a licensed estimator or train one with deepinv on GyroBlur-Synth.
2. On real frames, arbitrate gyro-H against image-H by reblur residual. Where image-H wins,
   the gyro is wrong (translation, moving objects, timing).
3. A disagreement concentrated at the near ground (the frame bottom, stored upside-down)
   is the translation detector. This is closer to Hu 2016's kernel refinement; cite it.

## Requested rig captures

One session with the capture settings used in flight:

1. 10 s static at each end (bias).
2. An LED flash visible in frame at the start and end (independent timing).
3. Slow rotations about each axis in turn, a few seconds each, in front of a distant
   textured scene, at 2–8 ms exposure and then at 190 ms. Score with the zero-motion null.
4. A checkerboard at several angles and distances, about 20 frames (intrinsics and distortion).

## Rebuilding H on GyroBlur-Synth — 26 September 2026 (train split only)

- **Path alignment** (`examples/path_alignment.py`; rule `15877cc`, result `11c16db`):
  `geometry.exposure_homographies` over samples `s…s+10` (rate sign +1, t_d = 0) has a
  forward floor 0.743× (CI 0.666–0.819) of the upstream generator's, winning 93 % of 40
  cases. The minimum is sharp at 0 ms. **The released generator is not the dataset's
  generator**; add this to the operator-provenance record next to H_cmf vs H_gyro.
- **Forward ablation** (`examples/forward_ablation.py`; rule `4cec96b`, result `f4e7790`):
  the gain is the SO(3) trapezoid integration (0.723, CI 0.643–0.797). Stream context is
  exactly neutral by construction. Excluding `sat_mask` regions lowers the floor to 0.01306.
- **Correction to that commit's reading.** The vendored `train.py` treats the stored PNGs as
  LINEAR RGB (RSBlur convention: Lin2XYZ directly, no gamma). So applying H to stored values
  *is* linear-light averaging, and the "LIN" row double-linearised, hence 5.8× worse. The
  operational rule is unchanged: apply H to stored values for GyroBlur-Synth. For
  CRF-encoded real frames (GyroVD-Real, GyroBlur-Real, drone), linearise first.
- **Train vs test blur differ** (vendored README and `train.py`). Train `avg_blur` is clean:
  saturation (`blur += α·sat_mask`, α ~ U(3,5), clipped) and Poisson–Gaussian noise in
  camera-RAW space are added on the fly in training. Test `avg_blur` already contains the
  saturation; the README does not say whether noise is included. Consequences:
  `sat_mask` marks light-source regions, not clipped pixels. A σ̂ from train `avg_blur` is
  model error only. Component 2's training loader must reproduce the `train.py` synthesis
  (steps 1–8, seeded), and the data term must model signal-dependent noise.
- **GyroBlur-Real exists:** a Google Drive link is in the vendored README. It has no ground truth.
