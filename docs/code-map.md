# Why each module exists

| Production module | Justification | Dedicated tests |
| --- | --- | --- |
| `study.py` | Execute a capped architecture/control study with matched training exposure and measured physical operator calls. | `test_study.py`: complete candidate accounting, config hash, baseline paths, failure report and synchronized MPS timing. |
| `validation.py` | Execute independent simulation checks of projected motion, quadrature and small-error covariance before scaling. | `test_validation.py`: analytic independent ODE, curved multi-axis G2 fixture, Monte Carlo G3 covariance/coverage and directional MTF. |
| `analysis.py` | Keep temporal frames and repeated training seeds from becoming false independent evidence. | `test_analysis.py`: unequal group sizes, balanced seeds/IDs, one-campaign refusal, deterministic bootstrap and known Holm corrections. |
| `restore.py` | Connect a checksummed real frame and explicit calibration to deterministic restoration and reviewable outputs. | `test_restore.py`: all baseline paths, lossless scientific output, mask/preview, calibration refusal, metadata/checksum mismatch and path escape. |
| `device.py` | Make accelerator placement explicit and prohibit hidden global fallback. | `test_device.py`: dispatch errors, all covariance modes, real MPS forward/gradient/optimizer parity and fixed-output PSNR. |
| `benchmark.py` | Prevent byte conversion, temporal trimming, orientation or failure filtering from changing a benchmark. | `test_benchmark.py`: hand PSNR/SSIM, clipping/truncation, GT rotation, 7,392 IDs and complete failure accounting. |
| `baselines.py` | Provide inspectable deterministic controls before interpreting learned gains. | `test_baselines.py`: dense Tikhonov, independent difference matrix, adjoint, analytic TV, convergence limits, center PSF sign and dense circular Wiener. |
| `transforms.py` | Keep intrinsics and sampling poses consistent with explicit image crops, resize and orientation. | `test_transforms.py`: analytic pixel centers, all orientations, intrinsics, crop halo equivalence and malformed geometry. |
| `intake.py` | Preserve raw TIFF values and bind images, timestamps and declared calibration with hashes and explicit exclusions. | `test_intake.py`: six exposure regimes, radiometry, raw formats, clock coverage/gaps, calibration round trip, missing/corrupt/duplicate images. |
| `data.py` | Preserve acquisition evidence and require explicit clock/event calibration. | `test_data.py`: raw nested CSV, bad records, integer precision, device ordering, exposure semantics. |
| `rsblur.py` | Reproduce GyroDeblurNet's RSBlur saturation and camera-noise synthesis so training inputs and sigma derivation match the published test conditions. | `test_rsblur.py`: hash-verified matrices, noiseless identity, saturation clipping, reproducible draws within train.py ranges, zero-mean signal-dependent seeded noise. |
| `geometry.py` | Convert body rates and calibration into reference-pose exposure geometry. | `test_geometry.py`: analytic rotations, irregular intervals, calibration, gradients, zero motion, timing degeneracy. |
| `operator.py` | Supply the exact forward/transpose pair required by model-based optimization. | `test_operator.py`: independent dense oracle, translations, linearity, adjoint, masks, gradients, small motion at large coordinates. |
| `uncertainty.py` | Use shared physical error directions without allocating an image-sized dense covariance. | `test_uncertainty.py`: dense algebra, Gaussian normalization, diagonal control, physical sensitivities, invalid covariance. |
| `solver.py` | Solve the explicit HQS normal equations and expose convergence diagnostics. | `test_solver.py`: dense solutions/derivatives, iteration limits, zero RHS, non-SPD and invalid inputs. |
| `model.py` | Connect shared priors to HQS/proximal-gradient updates and matched no-solve controls. | `test_model.py`: fixed points, gradients, operator dependence, serialization, algorithm controls and stage diagnostics. |
| `synthetic.py` | Exercise the complete research path without third-party assets or a shared blur renderer. | `test_synthetic.py`: determinism, continuous rendering convergence, independent observations, uncertainty controls. |
| `metrics.py` | Prevent hidden clipping, registration, masks, and nonstandard JSON values from changing scores. | `test_metrics.py`: hand-calculated MSE/PSNR, perfect match, fixed support, malformed inputs. |
| `experiment.py` | Make streaming training, resumable optimizer state, devices and evaluation traceable. | `test_experiment.py`: disjoint seeds, both packaged protocols, exact CPU resume, source/config checks, portable MPS checkpoints, failures and non-overwrite. |
| `cli.py` | Provide a small executable surface for the validated workflows. | `test_cli.py`: real command parsing, train/replay, read-only capture inspection, invalid commands. |

`__init__.py` is a package docstring only. The scalar dense reference in `tests/conftest.py` is exercised by the analytic interpolation and dense-solver comparisons; it does not call the production interpolation code.

No abstract plugin system, generic trainer framework, or speculative architecture family is included. Add a component only when its experiment and dedicated acceptance test are defined.
# Published-prior additions

- `drunet.py`: retain the licensed published denoiser architecture and checkpoint compatibility; dedicated upstream-output, padding, checksum and device tests.
- `pnp.py`: connect DPIR's published schedule and frozen prior to a spatial forward/adjoint pair; dedicated periodic FFT and spatial dense-reference tests.

| Published-work integration module | Justification | Dedicated validation |
|---|---|---|
| `gyrodeblur.py` | Load hash-verified original classes/checkpoint without CUDA-only scripts or global import pollution | source hashes, strict weights, direct forward parity, input/output contracts |
| `motion_field.py` | Supply starting index, calibrated geometry and exposure samples to original generator; retain poses for physical solver | analytic rotation, asymmetric tracks, short exposure, adjoint, invalid inputs |
| `published_run.py` | Stream a checksum-bound fixed-ID evaluation without exposing references to inference | score conventions, tamper rejection, duplicate IDs, failures retained |

`real_smoke.py` executes Protocol 006 on real Mono16/gyro data with explicitly provisional
assumptions, without creating a calibration record. Its dedicated `test_real_smoke.py`
checks raw preservation, crop geometry, clock/gap refusal, recorded numerical failure,
output artifacts and absence of sharp-reference claims.

`ircnn.py` loads the original IRCNN class/helper and frozen per-stage weight banks;
`test_ircnn.py` checks verbatim source hashes, strict checkpoint loading, bank boundaries
and independent weights with input gradients. `penalty.py` learns only bounded HQS
penalties; `test_penalty.py` checks baseline equivalence, finite-difference derivatives,
fixed controls and explicit numerical failure. Protocol 007 precedes both modules.

`penalty_study.py` runs the preregistered controlled paired pilot, selects on validation
only, and saves scalar/optimizer state for replay. `test_penalty_study.py` verifies
paired construction, failure-retaining metrics, checkpoint/selection and CPU resume
parity. Public-dataset quality is outside this module's claim.

`penalty_controls.py` executes post-selection DPIR, fixed/shared/learned IRCNN and
absent/shuffled-gyro comparisons using one common mask. Its dedicated
`test_penalty_controls.py` checks identical scored IDs, scalar provenance and retained
DPIR failures. It does not tune against evaluation targets.

`cmf_operator.py` converts released geometric CMFs into projective point poses, with
all-grid reprojection checks before use by a physical solver; `test_cmf_operator.py`
checks original-generator recovery, midpoint-preserving uniform controls and corrupted
field rejection. Protocol 008 fixes its tolerance before benchmark evaluation.

`spatial_profile.py` measures unchanged full-image physical baselines before committing
to a costly complete run. `test_spatial_profile.py` checks fixed regional metrics, source
binding, full-shape execution and retained solver failures. Its output is labeled as a
one-case engineering profile, never the full benchmark.

Protocol 008 extends `published_run.py` with immutable per-case completion records and
source-bound resume. Its dedicated tests exercise interruption, prediction corruption
and changed bindings. `cli.py` exposes the evaluator resume flag.

`cg_diagnostics.py` supplies an independent SciPy bilinear renderer and direct/SciPy/CG
comparisons for Protocol 009's development fixtures. `test_cg_diagnostics.py` verifies
boundary handling, direct-solution agreement, known Jacobi behavior and invalid systems.
It does not change the production solver or select settings on benchmark image quality.

`solver_study.py` executes Protocol 009's fixed development/precision/budget grid and
records a candidate cap only from true residual convergence. `test_solver_study.py`
checks bounded execution, failed-budget retention and independent-renderer rejection.

The explicit `spatial_profile.run(cg_steps=...)` option preserves the old default and
records the numerical budget. Its dedicated tests reject invalid budgets and confirm
that both IRCNN and DPIR receive the requested value. `published_run.prepare` excludes
filesystem metadata; its inventory test includes AppleDouble files in all three folders.

`input_audit.py` diagnoses gyro-slice provenance and forward-model discrepancy on the
frozen available cases without fitting calibration. `test_input_audit.py` covers exact
nanosecond parsing, cyclic pairing, bounds/checksum rejection, retained geometry failures
and an independent scalar translation renderer. `spatial_profile.py` optionally adds the
next-ID shuffled field and saves the common mask; its dedicated suite verifies that every
likelihood and score uses that support, and rejects missing or incompatible shuffle inputs.

`training_intake.py` validates the frozen training acquisition pilot and flags exact image
reuse and overlapping gyro windows before any split. `test_training_intake.py` covers
complete assets, pixel duplicates, touching/disjoint windows, missing/corrupt images and
invalid manifests/slices. It deliberately does not claim independent scenes from hashes.

`public_asset.py` retrieves public release assets atomically using their observed download
URLs. `test_public_asset.py` verifies validated reuse, PNG/CMF parsing, and rejection of
HTML errors or malformed files before promotion. No private credentials are extracted.

`natural_feasibility.py` runs Protocol012's preregistered matched-case gate before gyro/time
mismatches, using an independent SciPy renderer. `test_natural_feasibility.py` checks renderer
and adjoint tolerances, fixed noise/hypotheses, provenance and coverage rejection, quality
and convergence gates across both groups, and failure-preserving conditional execution.

`degradation_feasibility.py` supplies Protocol013's fixed temporal/noise/clipping/overlay
controls, guarded by the matched-case result. `test_degradation_feasibility.py` checks
analytic rotation interpolation, midpoint overlay identity, deterministic degradation
recipes, failed-gate/provenance rejection and retained restoration failures.
