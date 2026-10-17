# Protocol 002: data handling and benchmark validation

**Recorded:** 13 September 2026, before the next implementation stage. **Status:** proposed research protocol; numerical acceptance criteria and implementation order are specified below. Dataset versions, paths, independent groups, baseline assets and compute budgets must be populated in Freeze A before benchmark training. Freeze B precedes confirmatory testing. This document does not retroactively preregister the existing development runs.

The objective remains the July proposal's central question: does a gyro-derived spatially varying operator inside learned iterative restoration improve quality and robustness over deterministic and image-only alternatives? Correlated calibration uncertainty is a secondary mechanism hypothesis until it passes development gates. The [implementation audit](../docs/audit-2026-09-13.md) records the present gaps and negative uncertainty result.

## 1. Six local acquisition regimes

Source: `Data_acquisition_ReadMe.docx`, pages 1–3, visually reviewed on 13 September. The user confirms access to all six recordings. Only suffix `120113` is currently mounted under `/Volumes/PortableSSD/Zohar Research`; the other five paths and actual contents remain unverified. Treat the suffixes as identifiers, not evidence of chronological order or independent sessions.

All six are described as using an OD 1 neutral-density filter, the same nominal 1920 × 1200 Blackfly setup, and a 2 kHz Yost stream. Gain, black level, bit packing, shutter type, actual sampling intervals, focus and mounting must be verified per capture. Record documented settings separately from measured metadata.

| Suffix | Camera rate | Exposure | Exposure duty cycle | Nominal IMU intervals per exposure | Initial role and main concern |
| --- | ---: | ---: | ---: | ---: | --- |
| `120113` | 5 Hz | 190 ms | 95% | 380 | Existing development pilot; strongest long-exposure mismatch and integration stress. Already used in legacy tuning. |
| `120655` | 10 Hz | 90 ms | 90% | 180 | Long-exposure transfer and trajectory-curvature tests; substantial translation may remain. |
| `122057` | 30 Hz | 30 ms | 90% | 60 | Candidate first practical restoration regime after calibration; compare moderate blur with long exposures. |
| `120558` | 60 Hz | 16 ms | 96% | 32 | Candidate second practical regime and high-duty temporal diagnostics. Do not infer date/order from the suffix. |
| `123022` | 60 Hz | 8 ms | 48% | 16 | Blur/noise transition and mild-blur preservation; temporal gaps prevent treating the sequence as continuous exposure samples. |
| `123513` | 60 Hz | 2 ms | 12% | 4 | Low-blur/noise control, possible reference candidate after acceptance; very sparse sampling of each exposure and substantial inter-frame gaps. |

Counts in the table are nominal interval counts, not a hard sample-count filter. Include samples bracketing exposure boundaries. A 2 ms exposure may span only four nominal 0.5 ms intervals; interpolating to 64 quadrature points cannot recover unmeasured vibration. Report time quantization, bandwidth and dropout sensitivity explicitly.

### 1.1 What exposure changes and what it does not establish

Exposure duration is not a blur label: angular velocity, direction, scene depth, translation, gain and noise also matter. Summarize every regime by measured angular displacement, predicted spatial blur, exposure coverage, calibrated noise, saturation, valid image area and motion residuals. Report per-regime scores and an equal-regime aggregate; also report frame-weighted results separately. Otherwise a long 60 Hz recording can dominate a 5 Hz recording merely by supplying more frames.

The notes give maneuver speeds of 0.4–2.2 m/s and target/reference distances of 25.8–60.2 m from takeoff. As an **illustrative sensitivity calculation**, pure lateral camera translation gives approximately `blur_pixels = focal_pixels × lateral_speed × exposure / depth`, with nominal `focal_pixels = 8 mm / 3.45 µm = 2318.84`. Applying those speed and distance ranges yields:

| Exposure | Illustrative lateral displacement |
| --- | ---: |
| 190 ms | 2.93–37.57 pixels |
| 90 ms | 1.39–17.80 pixels |
| 30 ms | 0.46–5.93 pixels |
| 16 ms | 0.25–3.16 pixels |
| 8 ms | 0.12–1.58 pixels |
| 2 ms | 0.03–0.40 pixels |

These are not measured blur bounds: speed need not be lateral, listed distances are not per-frame depth, and actual camera poses are unknown. They explain why “gyro is a strong prior” is compatible with “gyro alone may not explain the airborne blur.” Test rotation-dominant and translation/parallax cohorts separately. Retain acceleration for diagnostics; it does not by itself recover velocity, gravity, depth or independently moving objects.

At equal illumination, aperture, filter and gain, 2 ms collects approximately 1/95 the photons of 190 ms. A short frame may therefore be much noisier. Do not normalize each frame by its maximum, label every 2 ms frame sharp, or pair separate recordings by file index. At 60 Hz and 2 ms exposure, only 12% of each frame period is observed: averaging consecutive frames leaves large temporal gaps and is not a physical 190 ms exposure. Any such augmentation is a separately labeled sparse temporal synthesis, with its approximation tested.

The recordings also confound exposure with frame rate, trajectory and possibly session conditions. A leave-one-exposure-out result measures transfer between these recordings; it does not isolate a causal effect of exposure. Use controlled simulations with the same scene and motion, and new repeated capture settings where feasible, for the causal exposure study.

### 1.2 Ingestion and calibration contract

Keep originals read-only outside Git. Create one capture manifest and per-frame records with these required fields:

| Group | Required information |
| --- | --- |
| Identity and provenance | Dataset/version, capture, scene, flight/session, rigid mounting/calibration group, frame ID, source-relative paths, checksums, license/consent scope and inspection history. |
| Raw clocks | Integer camera timestamp, exposure duration, integer IMU counter, host arrival clock, counter units, resets/wraps, timestamp event definition and missing/duplicate records. |
| Calibration | Intrinsics and distortion with covariance, camera-from-IMU rotation, gyro bias/noise, clock scale/offset/drift, exposure calibration, effective bit depth, black/white levels and noise model. Include source capture IDs and version/hash. |
| Image geometry | Shape, channels, pixel format, linear/display domain, crop/resize/orientation map, transformed intrinsics, reference pose and valid support. |
| Eligibility | Calibration status, bracketing/gaps, clipping, motion mismatch, reference quality, exclusion reason and assigned split. Unknown values remain explicit. |
| References | Optional reference ID, construction method, independent registration, radiometric conversion, residual blur/noise and acceptance results. Absence of reference is valid metadata. |

Use TIFFs for scientific processing; AVI is a viewing aid until its codec and precision are verified. `Mono16` storage does not establish 16 meaningful bits. Convert with calibrated black/white levels, preserving a documented physical intensity scale and saturation flags. Calibrate exposure/gain-dependent Poisson–Gaussian noise using independent dark/flat captures or label provisional estimates. Apply the same radiometric conversion to all methods; provide a documented display-domain adapter for RGB-pretrained baselines. For monochrome use, distinguish RGB channel replication from retraining a one-channel model.

The README's camera/host labels contradict the acquisition code: `time.time_ns()` is host time and `GetTimeStamp()` is camera time. Treat the stored columns according to verified code/SDK semantics. The script's normalized exposure columns and first-frame host offset do not establish synchronization. Confirm the camera timestamp event and sensor units; fit camera↔IMU clock offset and drift using independent excitation. Validate on a separate interval/capture and record identifiability. Constant angular rate alone cannot identify a timing offset in a midpoint-relative rotational blur model.

Share rigid calibration only across unchanged hardware mounting. Allow capture-specific clocks and documented bias/gain changes. Do not estimate new arbitrary extrinsics for every test image. If test-time calibration refinement is evaluated, bound it by the independent calibration uncertainty and permit only deployment-available inputs.

For each included exposure require endpoint bracketing and explain every missing packet. Initially flag gaps longer than four nominal IMU periods; additionally judge their projected-motion uncertainty relative to the exposure. Do not apply the legacy `380 ± 10` sample filter to all six regimes. Timestamp uncertainty inducing more than 0.25 pixel at its estimated 95th percentile belongs to a declared uncertain cohort, rather than silently entering the nominal calibrated set.

### 1.3 References and data splits

Use three distinct real-data products: calibrated motion/MTF targets, accepted paired reconstruction examples, and unpaired transfer recordings. A location marker called a “reference point” in the acquisition notes is not a sharp reference image.

For paired evaluation, use a static scene with a separately validated sharp exposure at the declared reference pose, preferably a synchronized reference camera or controlled repeatable acquisition. Accept pairs before viewing restoration outputs: proposed landmark registration error median ≤0.25 pixel and 95th percentile ≤0.5 pixel; independent residual-blur criterion ≤0.25 pixel on evaluated target ROIs; measured reference noise and fixed saturation/dynamic masks. Noise correction, if needed, is preregistered and reported alongside raw scores. Reference construction cannot use the evaluated restoration method. Registration derived from acquisition/input/reference is fixed for all outputs.

Treat `120113` as development permanently. Until independence is demonstrated, regard all six same-site recordings as one acquisition campaign for scene-generalization claims. Group related content, flights, calibration recordings and duplicate frames across regimes. No adjacent frames, overlapping bursts, scene crops or related raw motion intervals may cross train/development/test boundaries. A holdout recording from the same site can support limited within-site transfer, not a new-scene claim.

Reserve calibration data separately. Preserve official public splits. Build public development partitions from training groups only; audit original source-image and trajectory IDs for overlap. For the local exposure study, use grouped leave-one-regime-out development where possible, with uncertainty reflecting the small number of captures. A final real-camera claim requires new independent scene/session groups or evidence of such groups within the newly available data. Determine sample size using pilot group-level paired variance and the prespecified effect; six file names are not six proven independent experiments.

## 2. Public benchmark tracks

The benchmark is a particular release plus evaluator and permitted inputs. Never pool scores across tracks.

| Track | Data and allowed inference inputs | Purpose and eligibility |
| --- | --- | --- |
| **S: primary single-image gyro** | GyroBlur-Synth official split; one blurred RGB image, corresponding gyro and available calibration/exposure metadata. | Direct comparison to GyroDeblurNet. Audit its 11-sample indexing, coordinates and operator compatibility. Data/code/weight rights remain unresolved in inspected public materials; use only once cleared. [Dataset specification](https://github.com/hmyang0727/GyroDeblurNet) |
| **V1: center-frame transfer** | GyroVD-Syn with one blurred frame and its gyro/metadata, no neighboring image frames. | Tests a newer acquisition distribution and possible translation mismatch. Report zero-shot transfer separately from retraining on its training split. A retrained V1 experiment is not a GyroBlur-Synth result. |
| **V5: optional video** | GyroVD-Syn with the declared temporal window and gyro available to a video method. | Separate extension only after the single-image study. GyroDVD is an external video reference, not the primary same-input baseline. [Dataset and implementation](https://github.com/rimchang/GyroDVD) |
| **R: real unpaired gyro** | GyroBlur-Real, GyroVD-Real and accepted local recordings, using only their permitted deployment inputs. | Transfer, fixed visual panels, directional edge diagnostics, failures and degradation residuals. No PSNR/SSIM-to-ground-truth claim without accepted references. |
| **I: image-only restoration** | GoPro, RealBlur-J/R or RSBlur, with their official image inputs and splits. | Prior pretraining and image-only transfer. Do not invent measured gyro for these datasets. Added simulated trajectories create a separate controlled synthetic task. [RealBlur](https://github.com/rimchang/RealBlur), [RSBlur](https://github.com/rimchang/RSBlur) |
| **C: controlled mechanism suite** | Licensed sharp scenes, disjoint measured/simulated trajectories, independent dense renderer, known physical parameters and calibrated corruption. | Isolate spatial physics, uncertainty and exposure effects. Include realistic texture, multi-axis vibration, varied depth, noise/saturation and camera response. Separate matched-model tests from deliberately mismatched scenes. |

GyroVD-Syn releases 50,500 training, 5,000 validation and 7,700 test frames; real data has 10,000 frames. Its dataset has an explicit CC BY 4.0 statement. This does not clear the separate code/weights. The release applies validation/test noise and saturation already; do not add them a second time. Its `tau` caches are documented as training-only auxiliaries: prohibit them at ordinary inference unless an input-provenance audit establishes a legitimate deployment equivalent. Raw metadata-derived rotations must also be checked for reference/crop conventions. [Official release](https://github.com/rimchang/GyroDVD)

### 2.1 Reproduce the actual evaluator

**GyroBlur-Synth:** the official test script clamps predictions to [0,1], multiplies by 255 and casts to bytes before RGB PSNR/SSIM. Casting truncates; replacing it with rounding changes scores. Display gamma is applied later. Freeze the evaluator revision, scikit-image version, image mapping, color conventions and output conversion. Its script expects precomputed motion fields, so include field construction in reproducibility and total latency. [Official evaluator](https://raw.githubusercontent.com/hmyang0727/GyroDeblurNet/main/test.py)

**GyroVD-Syn:** the inspected evaluator requires scikit-image 0.17.2, rotates ground truth 90° clockwise, and excludes the first/last two frames of every 100-frame sequence. It expects **77 × 96 = 7,392 scored frames**, not all 7,700 released test frames. It reads saved image outputs and scales bytes to [0,1]. Preserve this orientation, endpoint selection and image mapping for V5; use the same scored center-frame IDs for a directly comparable V1 table, while explicitly stating different allowed image context. Freeze blur-size cohorts from released metadata rather than recomputing favorable partitions from results. [Official evaluator](https://raw.githubusercontent.com/rimchang/GyroDVD/main/evaluation/eval_Syn/evaluate_GyroVD_Syn.py)

**RealBlur:** use its specified alignment/intensity/evaluation convention for a leaderboard-compatible table. The fixed-registration scientific evaluation of our controlled local pairs is a separate protocol. Do not apply output-dependent registration to the latter just because an external benchmark does so. [Official evaluation entry point](https://github.com/rimchang/RealBlur#evaluation)

Before training a new method, verify evaluator behavior with hand-calculated fixtures and round trips, then reproduce an eligible released checkpoint. Require identical scored IDs and no missing outputs. Proposed reproduction tolerance: absolute mean difference ≤0.05 dB PSNR and ≤0.001 SSIM from the corresponding published checkpoint setting. If this fails, investigate version, data and preprocessing; label an unresolved reproduction honestly. Do not modify the evaluator to reach the paper number.

Released-checkpoint reproduction may access the official public test through the fixed evaluator for verification only. Log that access and the reported aggregates; do not inspect its per-case errors to select our architecture, calibration, training schedule or exclusions. Such a benchmark is publicly exposed and must not be described as an unseen private test. The independently held-out controlled and real groups provide the separate confirmatory evidence. Our method's final benchmark run follows Freeze B.

## 3. Baselines and controlled comparisons

Implement only the following initial comparison set. Keep every external repository, environment, checkpoint hash and patch list separate from the production package.

| ID | Method | What it establishes |
| --- | --- | --- |
| B0 | Observed image, plus a noise-matched denoising-only control | Prevents calling noise removal or unnecessary sharpening successful deblurring. |
| B1 | Global and separable gyro-kernel Wiener | Connection to legacy work with consistent radiometry and development-only regularization. |
| B2 | Spatial H with deterministic Tikhonov; add TV as the stronger deterministic control | Contribution of spatial modeling before a learned prior. Use identical boundary conventions; verify FFT Wiener only in its valid invariant case. |
| B3 | Capacity-matched image-only residual model | Whether improvement is explained by learned image processing alone. Match parameters within 5% where feasible; also disclose latency and training cost. |
| B4 | Gyro-conditioned prior without iterative physical solves | Whether explicit H/Hᵀ updates add value beyond motion features. Give it the same available gyro information and a matched optimization budget. |
| B5 | NAFNet under a declared training/pretraining regime | A practical strong image-only reference. It is a baseline, not a claim about the best model in September 2026. |
| B6 | Official GyroDeblurNet, once eligible | Direct modern single-image gyro comparator; report official checkpoint and matched-data retraining separately. |
| M0 | Our current ordinary-weight HQS model, then the selected stronger prior | Primary reference for further development. |
| M1 | Same prior with proximal-gradient unfolding | Tests the proposal's architecture question with common data and initial state. Compare both equal stage count and matched operator-call/latency budgets. |
| M2 | Diagonal uncertainty with identical marginal variance to M3 | Isolates the effect of cross-pixel correlation. |
| M3 | Structured calibration uncertainty | Mechanism hypothesis; presently unsupported by development results. |
| M4 | Learned pixelwise confidence with normalized likelihood and bounded scale | Stronger uncertainty alternative; cannot define the evaluation mask. |
| M5 | Bounded nuisance-parameter fitting | Compare marginalization with explicit fitting after a useful ordinary-physics baseline exists. |

Add one higher-capacity image-only challenger, selected on development evidence and feasibility: AdaRevD or EVSSM. Their official repositories provide trained-model paths, but training data, asset terms and exact settings still require inspection. AdaRevD's code license restricts use to noncommercial settings and requires retaining its license for redistribution; NAFNet includes MIT and BasicSR Apache terms; EVSSM includes an MIT license. Preserve component notices and verify weights separately. These are reasons to isolate baseline dependencies, not reasons to copy every network into the new package. [AdaRevD](https://github.com/INVOKERer/AdaRevD), [AdaRevD license](https://github.com/INVOKERer/AdaRevD/blob/master/LICENSE.md), [NAFNet license](https://github.com/megvii-research/NAFNet/blob/main/LICENSE), [EVSSM](https://github.com/kkkls/EVSSM), [EVSSM license](https://github.com/kkkls/EVSSM/blob/master/license)

For causal comparisons, keep training groups, augmentations, pixel exposure, losses, optimizer selection budget, initialization and stopping rules matched. Report parameter and compute differences. Separate (a) external pretrained, unchanged deployment, (b) matched-data retraining, and (c) real-data adaptation tables. A baseline pretrained on extra data cannot silently become an equal-training control. Real adaptation uses development captures only; adapted and zero-shot models receive separate rows.

For B1, first fix the global PSF to the calibrated trajectory at the image center, with support large enough to contain the exposure path; derive the separable control from its normalized horizontal/vertical marginals. An alternative pooled-kernel rule must be selected on development data and named separately. Use the same input calibration for global and spatial methods. Tune regularization per method with equal development search budgets; do not tune a Wiener parameter separately against each test reference. Keep the archived legacy output as historical evidence rather than quietly mixing its 8-bit processing with the new float-domain controls.

Run global versus spatial H, estimated versus oracle H, and correct versus absent/shuffled/wrong gyro controls. Oracle motion/calibration and sharp-derived caches are diagnostic inputs, never deployable results. Useful gyro dependence means correct information improves reconstruction; merely breaking a model with wrong gyro is insufficient. All applicable methods receive identical test corruption draws.

### 3.1 Diagnose uncertainty before scaling

First compare D, diagonal(D + JΣJᵀ) and D + JΣJᵀ with a fixed known sharp image, independent nuisance Monte Carlo draws and dense small-image reference algebra. Then vary pilot quality: known sharp pilot as a clearly labeled oracle, observed image, deterministic reconstruction and the ordinary-weight model. Check covariance scale, linearization range, solve conditioning and whether fixed optimization hyperparameters disadvantage a variant. Give each variant the same bounded development tuning budget.

Reject a claim of calibrated image uncertainty from forward-model covariance alone. Check signal-dependent measurement noise separately. If structured covariance still fails on the intended small-error distribution, retain ordinary/diagonal weighting and report the negative result; do not scale the novelty claim through a larger backbone.

## 4. Validation gates fixed before code

Thresholds below are project decision criteria, not definitions imposed by the literature. If a development feasibility check requires changing one, amend and date the protocol before examining confirmatory outputs.

| Gate | Acceptance criterion |
| --- | --- |
| G0: inventory and ingestion | Every included frame maps uniquely to checksummed raw image, exposure, bracketed IMU and calibration version. Malformed clocks, duplicates, gaps and missing values produce explicit outcomes. Every regime gets fixture tests. |
| G1: numerical physics | Relative adjoint error <1e-9 float64 and <1e-5 float32; derivative error ≤1e-3 away from knots; constant-image error ≤1e-5 on supported pixels. Test non-square/full-size geometry, crop/resize/orientation/halo, masks, multiple axes and curved trajectories. |
| G2: approximation and physical calibration | Independent renderer relative RMS error ≤1e-3 on declared fixtures; projected trajectory error median ≤0.25 pixel and p95 ≤0.5 pixel. Choose quadrature from 16/32/64/128 against a separately converged reference. Held-out directional MTF mean absolute error ≤0.05 over a calibration-validated part of 0.05–0.40 cycles/pixel. Include stationary optics/sensor response. |
| G3: uncertainty | Dense solve/logdet agreement within 1e-6 relative error in float64; Monte Carlo calibration-covariance error ≤10% on small fixtures in the declared linear range; nominal predictive coverage error ≤5 percentage points, reported with independent-trial uncertainty. A fixed-covariance update carries no exact marginal-MAP or convergence claim. |
| G4: deterministic restoration | Dense tiny-problem agreement, declared regularizer/boundary behavior, stable finite output, recorded convergence, and restoration error measured on independent controlled pairs. A failed baseline is investigated before interpreting learned gains. |
| G5: evaluator and baseline | Frozen scored IDs/domain, hand-verified metric fixtures, byte conversion/orientation tests and released-checkpoint reproduction within 0.05 dB / 0.001 SSIM or an explicit unresolved-discrepancy report. No leaderboard claim under an incompatible evaluator. |
| G6: practical training and devices | Interrupted/resumed CPU run reproduces uninterrupted training; device-neutral checkpoint replay; MPS output/gradient parity on defined fixtures (initial float32 absolute/relative tolerance 1e-4), complete forward/backward/optimizer smoke tests in every uncertainty mode; paired PSNR difference ≤0.01 dB for fixed checkpoints on a device-validation set. Record fallback operations explicitly. |
| G7: confirmatory readiness | Immutable manifests, method settings, checkpoint hashes, metric code, corruption draws, analysis and failure policy; final test groups never used for tuning. Baselines and independent physics evidence have passed their applicable gates. |

For G2 physical validation, use multiple target positions, depths and edge orientations on independent data. A single slanted edge supplies a directional response, not a unique 2D kernel. Distinguish “software gate passed,” “simulated physics gate passed” and “physical hardware gate passed”; the last cannot be inferred from the first two.

## 5. Metrics and claim rules

Report official per-image PSNR/SSIM for the named benchmark, with a separate float-domain scientific table on fixed support. Add LPIPS with its pinned implementation, weights and required channel/range conversion. For local monochrome data, channel-replicated LPIPS is secondary. Report MSE, directional MTF, edge overshoot/ringing and thin-detail preservation where references support them. Reblur residual, NIQE/BRISQUE/TopIQ and visual appearance are diagnostics on unpaired data; none establishes recovered truth alone.

The geometric/saturation/reference mask is determined from acquisition and input metadata before output inspection and is common to every method. Report its retained area. A learned confidence map must not decide which pixels count. A physically masked score is not substituted for a full-frame official score. Choose qualitative examples by fixed IDs or quantiles, show failures, and keep display transforms identical.

**Primary thesis hypothesis:** on the controlled calibrated suite, the selected physical unfolding improves over both the spatial deterministic baseline and the matched learned no-solve control by at least 0.20 dB mean paired PSNR, with multiplicity-adjusted lower confidence bounds above zero. Public benchmark competitiveness is assessed independently; success on custom simulation alone does not establish near-SOTA quality.

**Optional uncertainty hypothesis:** structured covariance improves over the matched diagonal control by at least 0.30 dB on the predefined moderate-corruption aggregate, with lower confidence bound above zero, while nominal quality meets the 0.20 dB noninferiority margin. Include learned confidence and nuisance fitting before claiming the mechanism beats those alternatives. This is a new prospective priority ordering; it does not rewrite the earlier development result.

**Near-SOTA criterion:** on a named single-image benchmark, the one-sided 95% lower confidence bound of `PSNR_ours − PSNR_best_eligible_baseline` exceeds −0.20 dB. Also require the SSIM lower bound above −0.005 and LPIPS upper bound below +0.010 where compatible LPIPS evaluation is available. Freeze the strongest eligible baseline using published/reproduced evidence and development data, not favorable final-test outcomes. If several baselines remain credible, apply the criterion against each fixed candidate. Report official frame-level means alongside grouped inference. These margins define this project's claim, not a universal community standard.

If the strongest direct gyro baseline cannot be legally or technically reproduced, report “competitive with the evaluated baselines” rather than near-SOTA. A literature table alone cannot bridge that gap. Refresh the eligible-method search immediately before Freeze B. This audit's candidate list is not an exhaustive September 2026 leaderboard. A SOTA claim additionally requires superiority over the current eligible leaders under matching evaluation; no guarantee is made that this approach will achieve it.

### 5.1 Statistics and failures

Use paired differences on identical samples. Keep official frame-weighted metrics for compatibility, but derive confidence intervals by independent scene/motion/session groups. Use multiway or hierarchical resampling when scenes, motions and repeated methods are crossed. Temporal neighbors and overlapping crops are not independent observations. If only one acquisition campaign exists, do not manufacture a population confidence interval by resampling its frames.

Train three final seeds for the selected model and key learned controls; if resources force fewer, reduce the claim and report the limitation. Treat training-seed variation separately from scene variation and report both. Use 10,000 bootstrap draws with a fixed analysis seed; use one-sided bounds for the stated noninferiority tests and predefined multiplicity control (Holm) for the primary superiority family. Size the independent test collection from development group-level variance before final acquisition/testing. The four existing development examples are excluded from confirmatory inference.

For runtime failures, retain the denominator, report coverage and failure reason, and show failure rate. For aggregate operational quality, use a preregistered return-input fallback and mark those cases; also report quality on completed outputs separately. Do not remove failed methods/cases or dynamically enlarge the timeout based on final-test performance. Numerical nonconvergence is reported distinctly from crashes and nonfinite outputs.

### 5.2 Robustness across exposures

Preserve the unchanged official test as the nominal benchmark. A separate controlled suite varies timing offset (0, ±0.5, ±1, ±2, ±5 ms), gyro bias (0, ±0.01, ±0.05 rad/s per declared axis), extrinsic rotation (0, ±0.1, ±0.5, ±1°), exposure scale (0, ±1, ±5%) and sample-dropout bursts (1, 2, 5, 10 ms). Test factors individually plus a seeded joint distribution, not the full Cartesian product.

Report errors both in physical units and relative to exposure duration/induced pixel motion. A 1 ms timing error is 50% of a 2 ms exposure but about 0.53% of 190 ms; its image effect also depends on angular acceleration and reference convention. Do not give them the same empirical severity label without calibration. Freeze moderate/severe cohorts from independent calibration/development evidence. Out-of-bracket intervals follow the declared rejection/fallback rule; do not extrapolate silently.

Separate translational/parallax, moving-object, rolling-shutter, saturation, radiometric and device-transfer cohorts from small calibration perturbations. Compare absolute quality at each level and an equal-weight moderate-level aggregate. Slow degradation from a poor nominal result is not robustness. Include zero-motion and short-exposure preservation tests so the model is penalized for destroying already useful detail.

## 6. Repository additions and implementation order

Add small modules only when their acceptance test and role are clear. Preserve the existing operator and solver interfaces while extending their inputs and diagnostics.

| Order | Deliverable | Dedicated tests and exit condition |
| --- | --- | --- |
| 1 | `datasets/` adapters, manifest schema, calibration records and a real-image inspection report | Schema round trips; all six exposure fixtures; lossless raw values; corrupted/missing inputs; join/exclusion reasons; clock and radiometry conversions. G0. |
| 2 | Geometry-aware transforms and independent physical/simulation validation | Analytic crop/resize/rotation of intrinsics; halo equivalence; multi-axis reference integration; calibration holdout; directional MTF. G1–G2. |
| 3 | Deterministic baseline runners and benchmark-specific metrics | Dense Tikhonov/TV references; invariant Wiener equivalence; official metric/orientation/quantization fixtures; exact scored-ID accounting. G4–G5. |
| 4 | Isolated external baselines and asset ledger | Pinned source/weight checksums, environment and license evidence; known checkpoint reproduction; input-only inference contract. G5. |
| 5 | Streaming trainer, resume, device selection and solver diagnostics | Tiny interruption/resume equivalence; no split leakage; deterministic sampler; output provenance; per-stage diagnostics; CPU/MPS parity and every mode's backward pass. G6. |
| 6 | Bounded HQS/proximal-gradient and stronger-prior study | Same data/initialization and tuning budget; unit tests for each stage; train/evaluate smoke tests; compute-matched comparisons. |
| 7 | Uncertainty diagnosis and full mechanism comparisons | Dense/Monte Carlo tests, fixed-pilot versus updated-pilot study, confidence/refinement controls, matched marginal variances. G3 before claims. |
| 8 | Freeze B, grouped evaluation and research release | Known synthetic statistical examples, clustering/seed/CI/failure tests, exact replay and complete case accounting. G7; model/dataset cards and result provenance. |

A local `restore` entry point should consume an image plus manifest/calibration and produce a restored image, declared display preview, mask and diagnostics. It must refuse to label unknown calibration as verified. Keep raw materials, credentials, caches and large weights outside Git; the repository stores permitted compact fixtures and content-addressed manifests/configurations. Track license versions per asset, retain notices, and add citation metadata when real author details are available.

Use MPS float32 for supported restoration/training after G6, and CPU float64 for calibration references and scientific metrics. Replace or explicitly offload the small unsupported covariance solve; do not silently turn on broad CPU fallback and label the result GPU-only. Benchmark at 256/512 patches, the public resolution and 1920 × 1200, with warm-up, device synchronization, median/p95 latency, peak memory and hardware/precision recorded. Include image transfer, geometry, covariance construction and iterative solves in total time; report network-only time separately. Full-resolution training needs a measured memory plan and tested halos/tiling. CUDA-only external kernels may need an isolated NVIDIA environment; compare speed only on common hardware or clearly separate hardware tables.

Before full training, profile a representative epoch and set a numeric compute budget in Freeze A. Initial architecture screen: HQS versus proximal-gradient, 3 versus 6 stages, one shared prior and at most two prior widths. Use equal exposure to training pixels and a capped development search per family. Advance at most two configurations to full training; uncertainty variants receive equal tuning budgets. Adding a third family or new pretraining data requires an amendment before final evaluation.

## 7. Freezes, deliverables and open decisions

**Freeze A, before benchmark training:** actual paths and checksums; dataset/code/weight permissions; exact public evaluator revisions; calibration sources and admissible parameter uncertainty; independent groups/splits; permitted inference inputs; radiometry/reference rules; training and architecture search budgets; hardware. The six-regime handling rules and scientific gates above are the implementation specification. Unknown paths, calibration and licenses are explicit unresolved fields, not invented defaults.

**Freeze B, before confirmatory testing:** final method and baseline set, training seeds/checkpoints, all metric/preprocessing code, independent test groups, perturbation draws, analysis/multiplicity rules, numerical tolerance and timeout/fallback policy, fixed visual cases, and dated claim wording. Archive a manifest hash and run exactly that evaluation. Record amendments and deviations; never present a post-test change as preregistered.

The next reviewable deliverables are: a six-regime inventory with calibration eligibility; a physical validation report; deterministic and released-checkpoint baseline reports; a device/memory report; a bounded architecture study; an uncertainty diagnosis; and finally a frozen comparative benchmark with grouped intervals and a claim-by-claim verdict.

Open decisions are the other five capture locations, exact camera/shutter and time semantics, independent calibration/reference availability, scene/session independence, eligible external asset terms, and profiled compute budget. Their absence does not block writing adapters and numerical fixtures; it does block the scientific claims that depend on them.

## Amendment 1 — 26 September 2026 (Freeze A, part 1)

**Reason.** User scope decisions of 25–26 September, and development evidence obtained on
the GyroBlur-Synth training split only. The text above is unchanged and remains the record
of 13 September. Where this amendment conflicts with it, this amendment governs. No M0, B2
or B4 output exists on any test split. Evidence is cited from `docs/PROGRESS.md` and
`reports/`. This commit is tagged `freeze-A1-002`. The items in A9 are frozen by Amendment 2
before benchmark training.

### A1. Scope

- **Single-image, rotation-only.** Translation is not modelled. It is a documented
  limitation on GyroVD, reported by stratum.
- **Tracks retained:**
  - **S** (GyroBlur-Synth, primary);
  - **V1** (GyroVD-Syn centre frame, single-image; see A6);
  - **R** (GyroBlur-Real, GyroVD-Real; diagnostics only).
- **Tracks dropped:** V5 (video) and I (image-only pretraining track).
- **Track C** is replaced by the injected-error tolerance curves of A7.
- **Drone captures** are a bonus under R; no claims rest on them.
- Comparisons are with **single-image** gyro methods only.

### A2. Forward model (Component 1), fixed

- **H.** H = `geometry.exposure_homographies`. The pose count comes from `geometry.pose_count`
  (95th-percentile pixel path, 2 px spacing, odd, at least 9).
- **Data-term support.** The full-exposure valid mask minus light-source regions
  (`sat_mask` > 0). GyroVD releases no such mask, so V1 has no light-source exclusion. This is
  a known asymmetry, not corrected.
- **Exposure window.**
  - S: samples s…s+10, midpoint s+5 (verified: `reports/path-alignment.json`).
  - V1: the recorded exposure start and end from GyroVD metadata; the convention is
    verified on V1 training data before any V1 training.
- **Calibration.**
  - S: ideal by construction (identity `camera_from_imu`, zero bias and offset).
  - V1: the axis mapping and any fixed offset are fitted once on the V1 *training* split by
    the forward floor, then frozen. The rate-sign convention comes from the documented sensor
    convention, because it is not blind-identifiable (`reports/blind-axes.json`).
- **Test-time gyro source.** M0, B2, B4 and DPIR build H from the raw gyro
  (`gyro_test.txt` plus the starting points). B6 uses the released motion fields. Both are
  deployment-available inputs; the difference is stated in every table.
- **Radiometry.** S PNGs are linear RGB (the RSBlur convention); H applies to the stored
  values. V1 follows its release's stored colour space, verified before training.
  CRF-encoded real frames are linearised before H.
- **Explicitly not modelled:** rolling shutter, lens distortion, optics PSF. Extensions need a
  further amendment.

### A3. Methods

| ID | Definition |
|---|---|
| **M0** (primary) | deepinv unrolled linearized ADMM with our H: 8 iterations. Prior: DRUNet-architecture denoiser initialised from the published colour DRUNet, fine-tuned end to end. Per-iteration step/penalty parameters come from a small MLP of the noise level. RGB. The network outputs every pixel; the data term acts only on the support (A2), so pixels outside it are prior-driven. |
| **M0-F** (declared ablation) | M0 plus an FFT-magnitude L1 loss, at a weight fixed in Amendment 2 |
| **B2** (sanity arm) | Spatial H with Tikhonov and TV (`baselines.py`). The regularisation is tuned on the S dev split over the grid fixed in Amendment 2. A 0.20 dB margin over B2 is expected to pass. **B4 is the informative contrast.** |
| **B4** (matched no-solve) | The same deepinv network with the data steps removed. Inputs, each as extra channels: our H's per-pixel displacement field resampled to a fixed **9 poses** (18 channels); the data-term mask; the same noise-level map. Initialised from the same colour DRUNet, with the **new input channels zero-initialised**, so it starts exactly as M0's prior. Parameters within 5 % of M0; equal optimizer steps and training pixels. Wall-clock and FLOPs are reported for M0 and B4. |
| **DPIR** (fixed reference) | Frozen DRUNet with our H, 8 stages, CG cap 300 |
| **B0** | The observed image |
| **B6** | Official GyroDeblurNet checkpoint on S (reproduced at 27.2759 dB). On V1: depends on compute (A8); GyroDVD's code and weights are unlicensed. |

- **Deferred to their own protocols:**
  - M1 (proximal gradient) and the other algorithm comparisons;
  - M2-gyro, M4, and a per-pixel Poisson–Gaussian noise map;
  - M5, which is the calibration-through-restorer novelty line.
- **Closed:** M3 (Protocol 014).

### A4. Noise, solver, training and model selection

- **Training inputs** get the `train.py` saturation and noise synthesis (`rsblur.py`), one
  seeded draw per sample per epoch.
- **σ is the blind estimate everywhere, in training and at inference, for every method:**
  `skimage.restoration.estimate_sigma` on the blurred input, averaged over channels,
  computed inside the data-term support. The network therefore learns the estimator's bias.
  The oracle σ is for development diagnostics only.
- **CG:** cap 300, rtol 1e-5. Non-convergence is reported, never silently accepted
  (`reports/cg-cap-check.json`: 0/40 failures at cap 300).
- **Model selection:** the final checkpoint for M0, M0-F and B4. No dev-based checkpoint
  selection.
- **Seeds:** three training seeds for M0 and B4.
  - The primary analysis averages seeds per image, then bootstraps groups.
  - Seed variance is reported separately (`analysis.py`).
  - A diverged seed (non-finite loss) is rerun with the next seed number; both are reported.

### A5. Splits and grouping

- **S test (640).** Untouched until Freeze B. Accesses so far, logged:
  - (1) the released-checkpoint reproduction (Protocol 008, verification only);
  - (2) the forward-only operator-provenance audit (no selection).

  B6's per-case scores (`reports/protocol008-full640-scores.jsonl`) exist, and may not be
  used to select, weight or exclude anything.
- **S train/dev.** The 5,500 on-disk training triples, after hash verification (G0).
  - **Groups are the connected components** of the graph in which two images are linked if
    they share a gyro starting position OR a scene block.
  - A scene block is the release's scene metadata if it exists, otherwise a run of 12
    consecutive IDs.
  - Dev = a seeded 10 % of groups.
  - The component-size distribution is computed and reported in Amendment 2. If the largest
    component exceeds 20 % of images, **fallback**: group by scene block only, and drop from
    dev every image whose gyro position also appears in train (losses counted).
  - The remaining ~9,100 images are used only if acquired before training starts.
- **S test bootstrap groups** use the same union rule on the test split's own starting
  points and IDs.
- **V1.** Official train/val/test; test untouched until Freeze B. Grouping and inference at
  the **video** level (77 test videos). Scored IDs follow the official evaluator (7,392).

### A6. Primary hypothesis (replaces the controlled-suite wording of §5)

On the S official test, and on the V1 official test if V1 is co-primary (A9), M0 improves
over **both** B2 and B4 by at least 0.20 dB mean paired PSNR.
- **Headline metric:** the official full-frame evaluator, `benchmark.gyroblur_metrics` at
  this commit (clamp to [0, 1], ×255, uint8 truncation, RGB PSNR/SSIM per its fixed settings).
  A support-only row is secondary.
- One-sided lower confidence bounds must be above zero after Holm adjustment over
  {B2, B4} × {primary datasets}.
- Confidence intervals: group-level paired bootstrap, 10,000 draws, fixed seed.
- Blur-size and translation strata are secondary and descriptive.
- The near-SOTA criterion of §5 applies against B6 separately. It is declared alongside the
  training-data disparity: B6 was trained on all 14,600 images, M0 on at most the acquired set.

### A7. Secondary analyses (descriptive)

Tolerance curves for M0, B4, B2 and DPIR:
- **Injected errors:** timing offset (±0.5, 1, 2, 5 ms), gyro bias (±0.005, 0.013,
  0.05 rad/s), extrinsic (±0.1, 0.5, 1°) and focal (±0.5, 1 %).
- **Design:** both signs are run, one factor at a time, with identical seeded draws across
  methods, using seed-0 checkpoints.
- **Data:** the S dev and V1 val splits. The V1 curves start from its real mismatch, and the
  zero-injection floor is reported.

Also reported: M0-F vs M0, and per-stratum results.

### A8. Budgets and compute

- **Compute: to be decided by the user** (Apple MPS vs a CUDA GPU).
- **Budget rule:** the M0 and B4 training budgets are equal in optimizer steps and training
  pixels. They are set numerically from a profiled epoch and recorded in Amendment 2. The
  same budget rule applies to B2's tuning grid.

### A9. Frozen by Amendment 2, before benchmark training

- **Whether V1 is co-primary.** This must be decided **before any V1 restoration output,
  including validation**. Otherwise the primary family would be chosen after seeing data.
- the V1 data conventions (A2);
- the compute and numeric budget (A8);
- the hashed S train/dev manifest, the component-size distribution and the groups (A5);
- the M0 and B4 hyperparameters;
- the FFT-loss weight;
- the B2 grid;
- a dev check of the blind σ estimator against the oracle σ (bias and spread), reported
  before training.

## Amendment 2, part 1 — 10 October 2026 (user decisions)

**Reason.** User decisions of 10 October 2026, after the auditor's review of the staged
SOTA plan. No V1 restoration output exists on any split. The GyroVD-Real and GyroVD-Syn
validation archives were being downloaded at this commit; the V1 test archive is not on disk.
The remaining A9 items stay open for part 2.

### B1. V1 is co-primary

- A6 applies to both S and V1. The Holm family is {B2, B4} × {S, V1}.
- Decided before any V1 restoration output, as A9 requires.
- The V1 test archive is downloaded only at Freeze B.

### B2. V1 sessions are not day-disjoint

- The official V1 train (505 videos), val (50) and test (77) splits share no video. However,
  all three are drawn from the same seven capture days (0413, 0415, 0419, 0420, 0425, 0426,
  0427).
- Any calibration fitted on V1 train or val and applied to V1 test is therefore a
  **within-day** result, and is labelled that way.
- GyroVD-Real (days 1029 and 1031; devices GP and S23) is the out-of-session set.

### B3. A GyroDeblurNet-initialised method needs part 2

- A method that starts from GyroDeblurNet's output (working name M6) is a new method family.
- Before any training, part 2 defines it together with a matched B4 counterpart: the same
  initialiser, fine-tuning budget and parameter tolerance.
- The S-dev Stage 0 measurements (matched gap; zero-training physics refinement of the
  GyroDeblurNet output) are non-confirmatory development work. GyroDeblurNet was trained on all
  14,600 S training images, so S-dev comparisons favour it, and they are labelled that way.

### B4. Preference study on R is retained

- It requires its own pre-registration (raters, image pairs, randomisation, analysis).
- It also requires an institutional ethics determination before any rater sees an image.
- It is descriptive under A1 (R is diagnostics only).

### B5. Calibration and translation fitting move to Protocol 015

- M5 (calibration through the restorer) and the planar translation term are specified in
  [Protocol 015](015-gyro-anchored-correction.md).
- Protocol 015 must be frozen before any fit. Until then A1 (rotation-only) and A2 (frozen
  calibration) govern every 002 method.

## Amendment 2, part 2 — 10 October 2026 (S dev split; tag `freeze-A2b-002`)

**Reason.** A5's grouping cannot be applied as written (`reports/s-groups.json`):
- The union graph (shared gyro start OR 12-ID scene block) is a single component of all 5,500
  images.
- The fallback leaves 20 dev images.
- The auditor's thumbnail check found no 12-ID block structure; scenes repeat at irregular ID
  gaps.

No dev output of M0, B2, B4, DPIR or B6 exists at this commit. The other A9 items remain open
for a later part.

### C1. The S dev split (replaces A5's S train/dev grouping)

- **Rule:** `examples/s_dev_split.py` (rule commit `80d39a1`, fixture fix `85d682e`, result
  `5fe2632`, `reports/s-dev-split.json`).
  - Motion units are gyro-timeline segments: starts over all 14,600 train entries, linked
    when their 11-sample windows overlap.
  - Dev = a seed-0 draw of 30 of the 296 segments (all 30 have on-disk images), giving 583
    dev and 4,917 train images, none discarded.
- **Images acquired later** map deterministically to the same segments. Images whose segment
  is in dev join dev; all others join train.
  - If all ~9,100 remaining images arrive, the same 30 segments give 1,537 dev images
    (10.5 % of 14,600).
  - If images are acquired later, every dev result is recomputed on the enlarged dev before
    Freeze B. Results from the 583-image dev are never mixed with the enlarged dev.
- **Label:** "motion-disjoint, scene-overlapping".

### C2. Known limits of the split

- **Scene overlap.** 60.0 % of dev images have a train image with thumbnail similarity > 0.9
  (76.5 % at 0.8, 45.5 % at 0.95). The release has no scene metadata, and a split disjoint in
  both scene and motion would discard about 42 % of images.
- **Motion-near.** The minimum dev–train start gap is 15 samples, so no window overlaps.
  However, 13.1 % of the 160 distinct dev starts have a train start within 22 samples
  (adjacent windows). Hand motion is smooth, so these are motion-near, not motion-identical.
- **GyroDeblurNet trained on all 14,600 training images,** so every dev image is in its
  training set (B3 of part 1).

### C3. Secondary reporting row

- Every dev result is also reported on the subset whose best train similarity is ≤ 0.9
  (about 233 images). The IDs are computed by `s_dev_split.py`'s thumbnail rule and
  committed as a report before any dev output exists.
- It is descriptive. The subset is selected by scene content, so its difficulty mix differs
  from full dev: compare methods within the row, never across rows.
- The same row is reported for the B2 grid and the blind-σ check.
- B2's regularisation (A3) is tuned on the **full** dev split. The ≤ 0.9 row only reports
  the tuned result.
- The row is never used for model selection (A4: final checkpoint, no dev selection).

## Amendment 2, part 3 — 10 October 2026 (clarifications before any dev output)

**Reason.** Implementation details found by the S0(a) engineering smoke test (2 dev images,
no metric recorded). No dev σ value and no dev output of any method exists at this commit.

### D1. Blind σ (implements A4's wording)

- A4's blind σ is `gyrorestore.pnp.blind_sigma` (commit `4b20747`): skimage's
  `estimate_sigma` (db2 HH median / Φ⁻¹(0.75), channel mean), restricted to coefficients
  whose filter footprint lies inside the data-term support.
- With a full support it equals `skimage.restoration.estimate_sigma(..., channel_axis=-1,
  average_sigmas=True)` to 1e-12 (`tests/test_pnp.py`).
- A9's dev check of blind σ against oracle σ uses this function, on the full dev split.

### D2. The DPIR reference uses colour DRUNet

- A3's "DPIR (fixed reference) | Frozen DRUNet" is the published **colour** DRUNet
  (`drunet_color.pth`, KAIR v1.0, SHA-256 `479abe3c…bec4b4`): M0's initialisation, so DPIR is
  M0 before training.
- Earlier DPIR numbers (`reports/h-restoration-check.json`, PROGRESS §4.3) used the grayscale
  DRUNet on luma with oracle σ. They are not comparable with any result under this part.

### D3. Devices

- B6 (GyroDeblurNet) runs on MPS, the device of its reproduction (`reports/protocol008-*`;
  the available-54 run's binding records `mps`).
- The device of every arm is recorded with each result. CPU/MPS parity for GyroDeblurNet
  (G6) has not been shown, so arms are never mixed across devices within one comparison.

## Amendment 2, part 4 — 10 October 2026 (M0 and B4 as implemented, before any training; tag `freeze-A2d-002`)

**Reason.** Implementation of A3. Nothing has been trained, and no dev output of M0 or B4
exists. The checks below are unit tests and smoke runs on non-dev train image 1 only.

### E1. M0 (replaces A3's M0 row)

- **Algorithm.** First-party unrolled half-quadratic splitting: DPIR's algorithm (MIT)
  made trainable. It is not deepinv's linearized ADMM. `gyrorestore.unrolled.Unrolled`
  (commit `56b5ce9`).
  - 8 iterations.
  - Each iteration solves (Hᵀ M H + ρ_k I) x = Hᵀ M y + ρ_k z by **20 warm-started
    conjugate-gradient steps** (rtol 1e-5), differentiated through.
  - Then z = D(x, σ_k), with one DRUNet shared across iterations, initialised from the
    published colour checkpoint (D2) and fine-tuned.
- **Why not linearized ADMM.** A single linearized gradient step per iteration risks a
  data step too weak to separate M0 from B4 on heavy blur. The user chose truncated CG on
  10 October.
- **Why not deepinv.** deepinv 0.4.2's unfolded models hold per-iteration parameters as fixed
  parameters, whereas A3 requires them to be a function of the image's σ. (Its HQS could
  otherwise express M0's CG data step.) deepinv is therefore not a dependency.
- **No DMBSR code is used** (it is unlicensed).
- **Schedule.** (ρ_k, σ_k) = DPIR's schedule for the image's blind σ_y (σ from 49/255 down to
  max(σ_y, 1e-3); ρ = 0.23 σ_y² / σ²), times exp(MLP(log σ_y)).
  - The MLP is 1 → 64 → 64 → 16, with a zero-initialised last layer.
  - The untrained M0 with exact solves therefore equals DPIR (`tests/test_unrolled.py`).
- **Implementation of H for training.** With fixed poses, H and Hᵀ use a custom autograd
  function whose backward is the other map (commit `58dc3d7`). Without it, one 256 × 256
  training step exceeded 30 GiB on MPS.

### E2. B4 (replaces A3's B4 row)

- The same network and schedule with the data solves removed.
- At every iteration the shared DRUNet's head receives: z (3), the σ map (1), the
  observation y (3), our H's per-pixel displacement field at 9 poses (18) and the
  data-term mask (1).
- **Displacement field** (`unrolled.displacement_field`, commit `c088128`):
  - poses = `exposure_homographies(..., samples=9)` with the same calibration and midpoint
    reference as M0's H;
  - each channel pair = H_j(p) − p in pixels, divided by a fixed 64 px;
  - zero where the mapped point leaves the image or lies behind the camera;
  - computed on the full image, then sliced for training crops (E3). The head channels for y, displacement and mask are zero-initialised,
  so B4 starts as M0's prior.
- Parameters: 32,658,960 against M0's 32,646,288 (+0.04 %).

### E3. Training crops

- A crop's operator shifts the principal point by the crop offset. Its full-exposure mask is
  recomputed inside the crop, so pixels whose path leaves the crop are invalid; sat_mask is
  then removed.
- The pose count is computed on the full image.
- Test: the crop operator equals the full operator restricted to the crop's valid pixels.

### E4. Measured cost (smoke, non-dev train image 1)

- MPS, batch 1, one 256 × 256 crop, mean of steps 2–4:
  - M0: 8.49 s per optimizer step;
  - B4: 1.09 s per optimizer step.
- **Extrapolation, not a measurement:** 10,000 M0 steps ≈ 24 h on this machine. A8
  requires equal optimizer steps and training pixels for M0 and B4.
- The numeric budget and the compute choice (A8) remain open until the user decides.

### E5. Open until part 5, before any training

This part does not make M0 or B4 training-ready. Part 5 must fix:
- the base training loss (A3 states only M0-F's FFT-L1 addition);
- the optimizer, learning-rate schedule, batch size and crop size;
- the crop-sampling rule (e.g. uniform, or reject crops below a valid-pixel fraction);
- where σ_y is computed in training (recommended: the full image's support, as at
  inference);
- the order of noise synthesis and cropping;
- the A8 budget and compute, including whether a declared compute-matched B4 arm is run;
- the latency reporting for M0, B4 and B6 alongside scores.

## Amendment 2, part 5a — 10 October 2026 (user decision: no non-physical control; tag `freeze-A2e-002`)

**Reason.** On 10 October the user decided that the thesis asks for a competitive physical
model, not whether physics beats a matched non-physical network. Nothing has been trained,
and no dev or test output of M0 or of method B4 exists.

### F1. Method B4 is dropped

- **Method B4** (A3's matched no-solve control; part 4, E2) is removed from the method set,
  together with its compute-matched arm and its code (`displacement_field` and the
  extra-channel path in `unrolled.py`).
- **Part 1 §B4 (the preference study on R) is unaffected.**
- **Consequence, stated once:** a win of M0 over B6 shows that the physical model beats the
  reference. It does not separate the contribution of the explicit H from that of the
  fine-tuned prior.
- **Superseded clauses.** Every mention of method B4 below is void. Where a clause also
  names other methods, it stands for them:
  - A2 "Test-time gyro source";
  - A3: the B4 row, and the B2 row's "B4 is the informative contrast";
  - A4: model selection and seeds;
  - A6: the whole comparison set (replaced by F2);
  - A7: the tolerance-curve method list;
  - A8: the budget rule;
  - A9: "M0 and B4 hyperparameters", which now reads "M0 hyperparameters";
  - part 1 B1: the Holm family (replaced by F2);
  - part 1 B3: M6's "matched B4 counterpart". M6 has no matched non-physical control, by
    the same decision;
  - part 4 E2 (all of it), and E4/E5's B4 timing, compute-matched arm and B4 latency.

### F2. Primary hypothesis (replaces A6's comparison set and part 1 B1's Holm family)

- **Primary:** on the S official test, and on the V1 official test (co-primary, part 1
  B1), M0 improves over **B6** (GyroDeblurNet).
  - **Superiority:** mean paired PSNR difference > 0, with a one-sided 95 % lower bound
    > 0. A6's 0.20 dB margin is intentionally removed for M0 vs B6.
  - **Holm** over {S, V1}. If only one dataset passes after Holm, the claim is per-dataset.
- **Measurement rules kept from A6:**
  - the headline metric is the official full-frame evaluator (`benchmark.gyroblur_metrics`),
    with support-only as a secondary row;
  - confidence intervals come from the group-level paired bootstrap, 10,000 draws, fixed
    seed;
  - blur-size and translation strata are secondary and descriptive.
- **Lesser level: near-SOTA (§5).** It is evaluated per dataset as a one-sided
  noninferiority level and is not part of the Holm family. It requires all of:
  - PSNR lower bound > −0.20 dB;
  - SSIM lower bound > −0.005;
  - LPIPS upper bound < +0.010, where compatible.
- **Eligibility.** B6 is the frozen comparator. The §5 eligible-method refresh still applies
  immediately before Freeze B, before any SOTA wording. Candidates to check, subject to
  code and licence: INformer (TIP 2024), GAMD-Net (arXiv 2402.06854), Ye et al., Sensors
  2026.
- **V1 training parity.**
  - The primary V1 row is M0 (trained on S, applied zero-shot) against B6 (the released S
    checkpoint, zero-shot).
  - Any V1-retrained pair is a separate row.
  - Whether B6 is retrained on V1 is decided before any M0 V1 output.
- **Descriptive rows, outside the Holm family:**
  - B2 (sanity arm);
  - DPIR, which is M0 before training (same H, same prior initialisation). M0 − DPIR is the
    "effect of training" row.
  - M0-F (A3's declared FFT-loss ablation) is retained.
- A4's seeds and final-checkpoint rule, and A8's budget, apply to M0 (and M0-F).

## Amendment 2, part 6 — 10 October 2026 (user scope: real-world images are the target; tag `freeze-A2f-002`)

**Reason.** The user, 10 October 2026: "the work should address real world blurry images.
the synthetic datasets are only the very baseline, but the interesting cases of course are
the real data". No output of M0 exists on any split. No R output of any method has been
inspected under this protocol. This part is frozen before any R or V1 output.

### G1. Track roles (replaces A1's "R: diagnostics only")

- **S (GyroBlur-Synth):** the baseline track. It is kept as frozen (parts 1–5a).
- **V1 (GyroVD-Syn):** the quantitative proxy for real mismatch (real gyro, real camera
  motion, ground truth). It is co-primary as in F2.
- **R (GyroVD-Real, GyroBlur-Real):** a **primary target** track with its own measures
  (G2). Claims there are never about PSNR to ground truth.
- **Drone captures:** qualitative only (unchanged).

### G2. Real-data evaluation, frozen before any R output

**Comparison.** M0 against B6, both trained on S and applied zero-shot (F2 parity), on
identical inputs. B0 (the blurry input) is a reference row. Real frames are linearised per
A2 before H; the linearisation rule is fixed in part 7, before any R output.

**R1, the primary real-data measure (GyroVD-Real only; it needs video).**
- For each pre-registered frame pair (i, i + k) of a video, estimate the relative rotation
  from feature matches on the **restored** frames: an essential matrix with K, then pose
  recovery (robust to parallax).
- **Reference:** R_gyro, the gyro rotation integrated between the two exposure midpoints
  under the frozen R calibration (G3).
- **Outcome:** the geodesic angle ‖log(R_estᵀ R_gyro)‖ in degrees.
- **Analysis:** M0 − B6 paired per pair. The per-video mean is the bootstrap unit (A6's group
  bootstrap). Superiority means the lower bound of B6's error minus M0's error is > 0.
- **Failures:** a pair fails for a method if it has fewer than N_min inliers or a degenerate
  RANSAC fit.
  - A failed pair is scored with a fixed penalty: the identity estimate's error,
    ‖log R_gyro‖.
  - Each method's failure rate is reported as a co-measure.
  - Analysing only the pairs where both methods succeed is not allowed.
- **Circularity, stated:** H uses the gyro within each exposure, the reference uses the
  gyro between frames, and both share the calibration. A wrong calibration biases both
  the same way.
- **Fixed in part 7, before any R output:** the detector and matcher (with licences),
  RANSAC thresholds, N_min, the stride k and the pair-sampling rule.

**R2, preference study** (part 1 §B4): pre-registered, blind and gated on an ethics
determination. It is analysed separately at α = 0.05 and is **not** in the Holm family.

**Descriptive only:**
- the inlier count;
- no-reference quality metrics, chosen **only** from GyroDVD's published real-data protocol
  (after reading it), with no additions after seeing outputs, and stated to be weak;
- the reblur residual (Levin bias noted);
- fixed-rule visual panels including worst cases.

**Scope.**
- R1 applies to GyroVD-Real only.
- GyroBlur-Real (single images) gets R2 and the descriptive measures only. It is labelled
  with its scene count until the download is complete (currently 11 of 99).

### G3. Calibration for R

GyroVD-Real comes from devices GP and S23 (days 1029 and 1031). Whether these match the V1
device is unverified, so A2's V1 calibration may not transfer. H and R1's reference both
need the axes, t_d, K (and readout, if adopted), per device. Part 7 fixes, before any R
output:
- which of these come from metadata or the documented sensor convention;
- which are fitted, per device, on a seeded **calibration subset** of GyroVD-Real videos,
  and by which declared criterion (e.g. the forward floor).

Calibration videos are **excluded** from R1 evaluation.

### G4. Holm family (replaces F2's {S, V1})

- The primary superiority family is {S, V1, R1}, Holm-adjusted.
- Adding R1 costs S and V1 some power. This is the user's trade-off for making real data a
  primary target.
- Near-SOTA stays per dataset, outside Holm (5a), for S and V1 only. R1 has no published B6
  number, so it has no near-SOTA level.

### G5. Methods that become relevant (each needs its own protocol before any output)

- **Protocol 015** (session calibration + per-frame translation): unchanged; its gate G
  runs on V1.
- **A residual learned operator (working name M7, Protocol 016):** r(t) = r_gyro(t) + Δr(t),
  with Δr a low-order, hard-bounded correction shared per video and w per frame. Δr = 0
  reproduces A2. Its degrees of freedom must pass a Cramér–Rao/Schur analysis like 015's.
  Not started.
- **A data-term confidence map W** (½‖W ⊙ (Hx − y)‖²) as an M0 ablation, for saturation
  and moving objects. Not started. Protocol 014's weighting evidence was weak.

### G6. Open user decisions (not decided by this part)

- Compute for M0 training (A8).
- Downloading V1 train (236 GB): the only real-mismatch training population.
- **If M0 trains on V1 train,** the primary V1 row ("both zero-shot from S") stops being the
  honest headline, and a matched pair needs a GyroDeblurNet retrain. Decide before any V1
  output.
- Bringing rolling shutter into H's scope (A1/A2 exclude it).
- A small real capture with ground truth (RealBlur-style), which would reverse the earlier
  decision not to depend on new rig captures.
- The 2026-09-26 decision "H derived zero-shot". A learned M7 would revoke it; a per-image
  fit (015 F) would not.

## Amendment 2, part 6b — 10 October 2026 (user decisions on part 6's open list; tag `freeze-A2g-002`)

**Reason.** The user's answers of 10 October to G6. No V1 or R output exists.

- **H correction:** a per-image fit (Protocol 015 F) using no training data. The
  2026-09-26 rule "H is derived zero-shot from gyro, exposure and intrinsics" stands. M7 /
  Protocol 016 (a learned residual operator) is not authorized.
- **V1 train:** only the 015 §4a streamed subset is fetched now. Its video IDs are
  recorded and excluded from any future training set. The full download is decided after
  015's gate G. Until then M0 trains on S only, so F2's zero-shot V1 parity holds.
- **Real capture with ground truth: yes.** This reverses the 2026-09-26 decision not to
  depend on rig captures. It needs its own capture protocol, frozen before any capture is
  evaluated, using §1.3's reference rules: registration ≤ 0.25 px median and ≤ 0.5 px p95,
  a residual-blur check, and a reference built without any evaluated method.
- **Adopted on the auditor's recommendation (not a user decision):**
  - Rolling shutter enters H only if an oracle per-row-timing forward-floor test on the
    V1 train subset shows a material gain. The numeric threshold for "material" is fixed in
    that test's pre-registered rule before it runs.
  - The confidence map W is deferred until after gate G.
- **No gyro-off image-only arm.**
- **Still open:** compute for M0 training (A8).

## Amendment 3 — 10 October 2026 (user decision: S test access 3, before any output of it)

**Decision (user, verbatim):** "we need to use our pipeline on the same 640 test images, scored
the same way, next to 27.28 / 0.7803 !"

- **Access 3 to S test (640), logged under A5:** our *current* pipeline, unchanged, in
  GyroDeblurNet's published setting. It is the analytic H (A2, ideal calibration,
  `pose_count`) followed by colour DPIR (D2; CG cap 300, blind σ by D1, support = H's valid
  mask minus `sat_mask`).
  - **Inputs:** the released test blurry images and the raw test gyro. Our pipeline never
    uses the released motion field.
  - **Scoring:** `benchmark.score_predictions`, the convention of the B6 reproduction (008),
    with input fallback on failure.
  - **Rule:** `examples/s_test_baseline.py`.
- **What it is:** a baseline row next to the paper's 27.28 dB / 0.7803 and our B6
  reproduction (27.2759 / 0.78020).
  - It is not Freeze B and not a confirmatory test.
  - It may not select, tune, weight or exclude anything. In particular it may not choose
    between methods or settings.
  - The final method is scored on the same 640 later. The reuse is disclosed with it; this
    access makes S test a reused test set, not a pristine one.
- **Statistics:** descriptive only, mean and per-image paired difference against B6. S test's
  bootstrap groups (A5) are not built yet.
- **Device:** Colab CUDA, one GPU type for all shards; shard = sorted-ID position mod the
  shard count.
  - The B6 device check passed on an L4: G6 max |ΔPSNR| 0.0046 dB against the MPS
    reproduction run, on 3 non-dev train images (`reports/s0a-device-parity.json`).
  - B6's test scores themselves are reused from 008. B6 is not rerun.
- **Test gyro indexing** (s = the starting-point line, samples s..s+10) was verified by
  access 2. That audit is `f6c7553:examples/operator_provenance.py`, with its report
  `reports/operator-provenance.json`:
  - a −3..+3 start-index sweep on 7 test cases has its minimum at offset 0;
  - on 40 test cases the gyro H beats the released field on the forward floor.
- **Run (user, 10 October 2026):** "go with 4 × L4", then, before any test output existed,
  "abort! launch one A100 instead".
  - The run is one A100 with a single shard (`--shards 1`).
  - B6 is not rerun here, so the L4 G6 check is not needed for this row.
  - The A100 becomes DPIR's reference device. Any later DPIR comparison on another GPU type
    needs its own parity check.
- **Cost:** measured on the L4 parity run as about 50 s per image for one DPIR, so about
  9 L4-hours in total. The run waits for the user's go and their choice of GPU.

## Amendment 4 — 10 October 2026 (V1 like-for-like baseline; before any frame of its set is read)

**Why:** the user's priority, verbatim: "if we want to beat SOTA we have to measure ourselfs
against the baseline". The auditor recommended the set.
- V1 val is fully allocated: G has 20 videos, 016 test has 29, and 1 is the smoke video.
- The 43 streamed train videos are reserved for the A2 calibration and for 015.
- V1 test waits for Freeze B.

**Rule:** `examples/v1_like_for_like.py`; its docstring is the frozen specification.
- **Videos:** the first 20 complete V1 *train* videos in archive order that are not among the
  43. Neither arm trained on GyroVD.
  - Their IDs join the permanent training exclusions.
  - Every file is SHA-256'd.
  - The ID report is committed before scoring is read.
- **Frames:** 5 per video from the official scored frames, by a fixed string seed. 100 frames.
- **Arms:** B0, B6 zero-shot and ours, all on the same frames, gyro, placeholder calibration
  and linearisation.
  - B6 uses its released generator, fed 11 linearly interpolated exposure samples (the
    generator's fixed input).
  - Ours is the A2 analytic H with colour DPIR.
- **Metrics:** official PSNR/SSIM (`gyrodvd_metrics`) and LPIPS (pyiqa 0.1.16).
- **Statistics:** video-level paired bootstrap. Descriptive only, labelled "train-split videos,
  same capture days as V1 test"; not the F2 co-primary test.
- **Device:** one A100. This is V1's reference device, and every later V1 comparison (016) runs
  on it.
  - First stage: a B6 G6 check against the committed MPS outputs (|ΔPSNR| ≤ 0.01 dB), or abort.
  - B6 portrait smoke (MPS, the declared V1 smoke video, no metric): 1920 × 1080 input and a
    16 × 960 × 540 field; finite output in 1.6 s.
- **Expected days:** probably all 0427, because the 43 already stopped inside that day.
  "≥ 2 days" is not achievable without reading far more of the archive. Stated, not fixed.

## Amendment 5 — 11 October 2026 (V1 like-for-like: ours with the σ floor; before any frame is restored)

**Why:** the V1 σ diagnostic (9f81b6d, ee8ab6f) showed that the blind σ (~0.2/255 on GyroVD-Syn)
makes DPIR invert model error: −5.1 dB vs B0 on the calibration frames. The preregistered fixed
floor σ = max(blind, 7.65/255) ("floor3") recovered ~4.5 dB. IRLS at c = 3 × floor gave no
gain (7e00041). User, verbatim: "go with L4".

**Rule:** `examples/v1_lfl_floor3.py`; its docstring is the frozen specification.
- **Frames:** the same 100 frames as Amendment 4, re-streamed. Every file's SHA-256 must match
  the committed set before any restoration.
- **New row:** "ours (floor3 σ, A2 t_d = +5 ms)". Descriptive. B0, B6 and the old "ours" row
  are reused from 2a32e9d, not rerun.
- **Selection disclosed:** floor3 and t_d were chosen on the 20 calibration frames from the
  43 reserved videos, which are disjoint from these 100. floor3 was the better of a
  preregistered pair (floor1, floor3); oracle σ is not deployable.
- **Device:** one L4 via `colab run`, so the VM releases itself. The earlier V1 rows ran on
  the A100; this device difference is stated.
- **Statistics:** paired video-level bootstrap of floor3 against B6, B0 and the old ours row.

**Run log (Amendment 5):**
- **Attempt 1** (`colab run`, L4, session v1f3, 11 October 2026 ~08:19–08:47): the local client
  lost its connection during the re-stream, after 18 of 20 videos, before the SHA check. `colab run`
  then stopped the VM. No frame was restored, and no score was produced or read.
- **Attempt 2:** the same committed rule (9a3d0cd), unchanged. L4 session v1f3b runs a detached
  job; a local watcher does bounded checks (60 s limit) and releases at JOB_DONE or 3 h.
- **Attempt 2** (v1f3b, ~09:48–10:16): the re-stream failed at ~27 GB (14 of 20 videos) with
  `tarfile.ReadError: invalid compressed data`. No frame was restored and no score was produced.
  - Cause: `Chain` treated a dropped HTTP connection's short read as the end of the part and
    moved on to the next part.
  - Fix (engineering only; output unchanged and still SHA-verified): resume the same part at its
    byte offset with HTTP Range. Tested against a straight read across a forced reconnect.
- **Attempt 3:** the same rule with the fixed stream, plus a VM-side self-release backstop.

## Amendment 6 — 11 October 2026 (GyroBlur-Real, descriptive; before any GyroBlur-Real output)

**Why:** the user, verbatim: "please run also our's and baseline on the real testset". They
chose GyroBlur-Real and the size "5 frames per video". GyroBlur-Real has one image per
scene, so all scenes are used.

**Data:** all 99 scenes, downloaded by the user from the authors' Google Drive folder on
11 October 2026. 405 files, each equal to its zip CRC. Stored at
`PortableSSD/Zohar Research/benchmarks/GyroBlur-Real_dl/GyroBlur-Real`.

**Rule:** `examples/r_gyroblur_real.py`; its docstring is the frozen specification.
- **Inputs:** both arms get exactly B6's released real-data inputs:
  - the DNG decode;
  - 760 × 1000 size;
  - the 11-sample gyro window over the 50 ms exposure (every scene);
  - B6's hard-coded S22 K.
- **B6's field:** a line-by-line port of `real_data/test.py`. Two independent ports agree
  exactly (max |Δ| = 0).
- **Sign convention:** B6's real-data field is the negative of its synthetic generator's for
  the same inputs (ratio ≈ −1.00). So ours does not assume B6's axis flips.
- **Our axes:** fitted among the 24 proper signed permutations by the forward floor, on 10
  seeded calibration scenes, with B6's output as the sharp proxy (there is no ground truth).
  The fit is frozen and the calibration scenes are excluded from every comparison.
- **σ:** floor3, the V1 rule.
- **Metrics:** NIQE, BRISQUE and TopIQ-NR (KonIQ), as in GyroDVD's real-data table. Weak and
  descriptive (G2). Fixed-rule panels.
- **Device:** B6 for the calibration runs on MPS (G6-checked). The run uses one L4: a
  detached job, a bounded watcher and a kernel self-release backstop.
- **Out of scope:** no claim of superiority. GyroVD-Real (R1) is a separate step.

## Amendment 7 — 12 October 2026 (S test inputs: input statistics only; before any statistic is computed)

**Why:** S0(a) found DPIR scoring 18.6 dB on synthesised dev inputs against 21.0 dB on the
released test inputs, while B6 scores about the same on both (27.19 vs 27.28). Before any
017 training on our synthesis, the auditor asked to check whether our degradation matches
the released test degradation.

**Access:** the 640 test/avg_blur and sat_mask inputs that access 3 already read.
- Input statistics only.
- No sharp images, no method outputs, no selection.

**Rule:** `examples/s_input_stats.py`; its docstring is the frozen specification.
- **Reading:** if the statistics match, the gap is scene difficulty and training proceeds
  as planned.
- If they differ, 017's training synthesis is aligned to the test inputs' statistics,
  inputs only, before any training.

## Amendment 8 — 12 October 2026 (Gate R-paper: reproduce B6's published GyroBlur-Real-S scores; before any output)

**Why:** the user added a goal on 12 October: beat the baselines on the real sets' published
metrics too, with no training on real data. The auditor required a reproduction gate first,
like G5 for S. Our port of B6's real-data path gives NIQE 6.98 / TopIQ 0.326 (A6), while the
paper's Table 1 gives 4.47 / 0.548.

**Lead:** the released `real_data/test.py` computes the DNG demosaic and discards it. The
network then reads `./blurry.png` from the working directory, so the paper's input may have
been the PNG shipped in each scene folder.

**Rule:** `examples/r_gbr_repro.py`; its docstring is the frozen specification.
- **Arms:** B6 and B0 only.
- **Scenes:** all 99 (083 is absent from the authors' folder).
- **Input variants:** raw, png, png-lin.
- **Metrics:** pyiqa NIQE (two implementations), BRISQUE (two), TopIQ-NR.
- **Tolerance:** NIQE ±0.30 and TopIQ ±0.030, fixed before any output.
- **Pass:** the first matching variant becomes the GyroBlur-Real input and metric convention
  for every arm from then on.
- **Fail:** the result is labelled "unresolved discrepancy" (§2.1), and only same-pipeline
  head-to-head results are reported.

**Device:** one T4 (inference only), with a detached job, a bounded watcher and the kernel
backstop.

**GyroVD-Real targets** (GyroDVD Table 2, B6 retrained on GyroVD-Syn): NIQE 3.72 / BRISQUE
33.59 / TopIQ 0.3866. Reproducing them is part of R1, which needs its own rule.

**A8 result (12 October 2026, rule `9965ff0`, staging split `3f4b3f5`):** Gate R-paper is
**not passed**, so the label is "unresolved discrepancy".
- **Runs:** CPU staging, then one T4 for about 12 minutes. All 99 scenes ran and every metric
  loaded.
- **Orientation:** the png orientation check passes (median luma correlation 0.79 for k=3,
  −0.02 for k=1).
- **B6 means (NIQE pyiqa / NIQE matlab / TopIQ):**
  - raw: 6.91 / 4.57 / 0.324;
  - png: 5.88 / 4.23 / 0.276;
  - png-lin: 4.84 / 3.71 / 0.294.
- **Reading:**
  - NIQE can land within ±0.30 of 4.47 (raw with the MATLAB-style NIQE, 4.57), so the NIQE gap
    can be explained by which implementation is used.
  - No variant comes near TopIQ 0.548 (the maximum is 0.324), so the TopIQ gap remains
    unexplained.
  - From here on, GyroBlur-Real reports only same-pipeline head-to-head results (the A6
    path). Any further reproduction variant needs a new amendment.
- **Files:** `reports/gbr-repro/` (rows, summary, panels for scenes 001, 050 and 100).

**A8 closure (12 October 2026, auditor agreed):**
- **NIQE:** reproduced. The raw path with MATLAB-style NIQE gives 4.57, against the paper's
  4.47 (within ±0.30). Any future comparison with the paper's NIQE uses exactly that setup.
- **TopIQ:** an unresolved discrepancy, now closed.
  - GyroDVD reports B6 at TopIQ 0.3866 on GyroVD-Real, in the same range as ours, which
    suggests the paper used a different TopIQ setup.
  - The auditor's optional check of other TopIQ weights (flive, spaq) was not run. Only 3
    of the 99 B6 outputs were kept, and the user rules out compute on the Mac.

## Amendment 9 — 17 October 2026 (Gate R-paper, part 2: what moves B6's TopIQ; before any output)

**Why:** the user asked us to understand how to reproduce the paper's GyroBlur-Real-S numbers
("we might learn something important"). A8 matched NIQE (raw path, MATLAB NIQE 4.57 vs 4.47)
but not TopIQ (max 0.324 vs 0.548). The paper's sources were checked on 17 October:
- Table 1: TopIQ is "trained on KonIQ-10k".
- The supplement: "we use only raw DNG images … demosaicked … postprocess() of the Python rawpy
  package".
- The repo ships no metric code and only the synthetic checkpoint.
- Not stated anywhere: the metric library, its version, the scoring resolution, or the rawpy
  colour arguments. Also, `real_data/test.py` discards its own decode, so the authors' real
  evaluation script is not the released one.

**Rule:** `examples/r_gbr_sens.py`; its docstring is the frozen specification.
- **Arms:** B6 and B0 only.
- **Scenes:** all 99.
- **Factors:** colour/precision (raw8 = A6/A8, srgb8, srgb16) × pyiqa version (0.1.16, 0.1.13,
  0.1.10).
- **Metrics:** NIQE (two implementations) and TopIQ KonIQ; the TopIQ flive and spaq variants
  are recorded for information only.
- **Gate:** the A8 tolerances (NIQE ±0.30, TopIQ ±0.030), with the order fixed before any
  output.
- **Sanity check:** raw8 must equal the A6 prep bit for bit (scene 001 checked locally: equal).
- **Not in this rule:** full-resolution inference. The released path is 760 × 1000, and B6's
  field port is fixed at /4. It needs its own amendment if this one leaves TopIQ unexplained.

**Device:** one T4, about 40 min. No Drive mount is needed:
- the DNGs are fetched from the authors' public folder and SHA-checked against the SSD copy;
- the A6 metas and prep PNGs are uploaded from the SSD;
- every B0/B6 output PNG and every score row is downloaded to the SSD.

Cap: 1 unit.

**A9 revision (17 October 2026, auditor, after the smoke; before any output on the 20-scene
sample).**
- **Smoke** (local CPU; the 3 outputs A8 kept, 001/050/100): topiq_nr and NIQE are identical
  to 3 decimals in pyiqa 0.1.10, 0.1.13 and 0.1.16. The version axis is dropped, and only
  0.1.16 is used. srgb-gamma (the rawpy defaults) is added.
- **Before any B6 run at full resolution:** a model-free test on the blurry inputs.
  - Scenes: 20 seeded scenes ("a9-res").
  - Variants: raw8, srgb8 and srgb-gamma, each at full resolution and at 760 × 1000.
  - Metrics: niqe_matlab and topiq_nr.
  - Device: a Colab CPU VM.
- **Go rule** (in `r_gbr_sens.py`): go only if full resolution raises the mean input TopIQ by
  ≥ 0.10 and keeps the mean input NIQE within 0.30 of its 760 × 1000 value. Otherwise A9 closes
  with the auditor's wording.
- **Timing smoke:** scene 001 (not in the sample), raw8 small reproduces A8's B0 exactly
  (6.564 / 0.110). Full resolution takes about 20 s per score on CPU.
- The paper has no row for the blurry input (checked), so the comparison is within our own
  setup.

**A9 result (17 October 2026, rule `5cb6498`): CLOSE.** Colab CPU VM, high memory, about 50 min.
The 20 DNGs were fetched from the authors' public folder, and every SHA equals the SSD copy.
- **Mean input scores, 20 scenes** (NIQE-matlab / TopIQ-KonIQ, 760 × 1000 → full):
  - raw8: 6.73 / 0.182 → 4.46 / 0.265 (TopIQ +0.083, NIQE −2.27);
  - srgb8: 6.77 / 0.178 → 4.45 / 0.237 (+0.059, −2.31);
  - srgb-gamma: 6.77 / 0.176 → 4.51 / 0.227 (+0.051, −2.26).
- **Go rule:** no variant passes. Every TopIQ rise is below 0.10, and every NIQE shift is about
  7.5× the 0.30 tolerance. So no B6 full-resolution run.
- **Reading:**
  - Full resolution is not the paper's setup. It would move B6's NIQE far from the 4.47 that
    we reproduce at 760 × 1000.
  - pyiqa version (smoke) and colour do not move TopIQ either.
- **Statement for the thesis:** "the paper's TopIQ setup is not recoverable from its sources;
  NIQE reproduces (raw path, MATLAB NIQE, 4.57 vs 4.47); TopIQ is reported head-to-head only
  under our fixed setup".
- **Files:** `reports/gbr-sens/`. Two attempts were lost before this run: a 100 MB upload
  timed out, and the standard CPU VM ran out of memory. Neither produced a scored output
  beyond one row.
- **Auditor ruling on the closure (17 October 2026):** accepted, and not to be revisited.
  - Full resolution moves the input NIQE by about −2.3, roughly 7.5× the tolerance. So the
    4.57 vs 4.47 match is positive evidence that the paper scored NIQE at about 760 × 1000.
  - TopIQ +0.083 (raw8, the best variant) is below the pre-registered +0.10.
