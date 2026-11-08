# Why each module exists

| Production module | Justification | Dedicated tests |
| --- | --- | --- |
| `geometry.py` | Component 1: convert gyro rates, exposure and calibration into reference-pose homographies (SO(3) trapezoid exp map), and size the pose count zero-shot. | `test_geometry.py`: analytic rotations, irregular intervals, calibration, gradients, zero motion, timing degeneracy, analytic roll-arc pose count. |
| `operator.py` | Supply the exact forward/adjoint blur pair that model-based restoration needs. | `test_operator.py`: independent dense oracle, translations, linearity, adjoint, masks, gradients, small motion at large coordinates. |
| `motion_field.py` | Run GyroDeblurNet's released generator verbatim and keep its poses, for the reproduction and the old-H comparison. | `test_motion_field.py`: analytic rotation, asymmetric tracks, short exposure, adjoint, invalid inputs. |
| `rsblur.py` | Reproduce GyroDeblurNet's RSBlur saturation and camera-noise synthesis, so training inputs and the sigma derivation match published test conditions. | `test_rsblur.py`: hash-verified matrices, noiseless identity, saturation clipping, reproducible draws within train.py ranges, zero-mean signal-dependent seeded noise. |
| `solver.py` | Solve the normal equations by conjugate gradients and expose convergence diagnostics. | `test_solver.py`: dense solutions and derivatives, iteration limits, zero RHS, non-SPD and invalid inputs. |
| `pnp.py` | Connect DPIR's published schedule and frozen prior to a spatial forward/adjoint pair. | `test_pnp.py`: periodic FFT and spatial dense references. |
| `unrolled.py` | M0: DPIR's HQS made trainable, with truncated-CG data solves on our H and a σ-dependent schedule (002 Amendment 2 parts 4 and 5a). | `test_unrolled.py`: untrained schedule equals DPIR, exact solves equal `restore_pnp`, gradients reach prior and schedule, crop-operator rule, invalid inputs. |
| `recipe.py` | Protocol 016: the IMU-to-H-recipe network (tokenizer, FiLM dilated 1-D conv encoder, bounded Δω head), batched exact geometry and pose counts, the grid_sample training renderer and the §5 gyro corruption. | `test_recipe.py`: batched geometry and pose counts equal `geometry`, renderer equals `MotionBlur` (identity, translation, rotation, borders, behind camera), E3 crop rule, untrained recipe equals the analytic H, finite gradients, corruption ranges, MPS fails loudly. |
| `drunet.py` | Keep the licensed published denoiser architecture and strict checkpoint loading. | `test_drunet.py`: upstream output, padding, checksum, device. |
| `ircnn.py` | Load the original IRCNN classes and frozen per-noise weight banks (optional robustness restorer). | `test_ircnn.py`: verbatim source hashes, strict bank loading, schedule rejection. |
| `baselines.py` | Provide inspectable deterministic controls (Tikhonov/TV, B2; Wiener). | `test_baselines.py`: dense Tikhonov, independent difference matrix, adjoint, analytic TV, convergence limits, centre PSF sign, dense circular Wiener. |
| `uncertainty.py` | Represent observation covariance as diagonal plus low rank, and propagate calibration covariance through H (the M2-gyro and M3 arms). | `test_uncertainty.py`: dense algebra, Gaussian normalization, diagonal control, physical sensitivities, invalid covariance. |
| `device.py` | Make accelerator placement explicit and prohibit hidden global fallback. | `test_device.py`: dispatch errors, CPU transfer, MPS covariance gradients. |
| `metrics.py` | Keep hidden clipping, registration and masks from changing scores. | `test_metrics.py`: hand-calculated MSE/PSNR, perfect match, fixed support, malformed inputs. |
| `benchmark.py` | Named benchmark conventions (GyroBlur-Synth and GyroVD scoring), plus GyroBlur-Synth K, luma and gyro reading. | `test_benchmark.py`: hand PSNR/SSIM, clipping and truncation, GT rotation, 7,392 IDs, failure accounting, gyro parsing. |
| `analysis.py` | Keep temporal frames and repeated seeds from becoming false independent evidence (paired, group-level bootstrap). | `test_analysis.py`: unequal group sizes, balanced seeds/IDs, one-campaign refusal, deterministic bootstrap, Holm corrections. |
| `gyrodeblur.py` | Load the hash-verified original GyroDeblurNet classes and checkpoint without CUDA-only scripts. | `test_gyrodeblur.py`: source hashes, strict weights, forward parity, input/output contracts. |
| `published_run.py` | Stream a checksum-bound fixed-ID evaluation of the published network without exposing references to inference. | `test_published_run.py`: score conventions, tamper rejection, duplicate IDs, retained failures. |
| `public_asset.py` | Fetch public dataset assets with verified identity. | `test_public_asset.py`. |
| `training_intake.py` | Verify and hash the GyroBlur-Synth training triples before they are used. | `test_training_intake.py`. |
| `intake.py` | Preserve raw TIFFs and bind images, timestamps and calibration with hashes (drone captures). | `test_intake.py`: exposure regimes, radiometry, raw formats, clock gaps, calibration round trip. |
| `data.py` | Read the actual drone acquisition schema (camera timestamps, Yost IMU) without guessing clocks. | `test_data.py`: nested CSV, bad records, integer precision, ordering, exposure semantics. |
| `saturation.py` | 019 §13: input-derived saturation mask (never the dataset's sat_mask). | `test_saturation.py`. |
| `refine.py` | 019 §13: post-refinement head after the unrolled solver. | `test_refine.py`. |
| `artefacts.py` | 019 §23: reference-free artefact statistics (echo ratio, ripple). | `test_artefacts.py`. |
| `perturb.py` | 019 §26: H-error generator over the frozen ranges (world vs model); §31 alignment error dr, RecipeNet labels/correction (S path and exposure_homographies path). | `test_perturb.py`. |
| `adapter.py` | 019 §27: LoRA + zero-init side-stem adapter on frozen DRUNet (placement arm vs the refiner). | `test_adapter.py`. |
| `predictor.py` | 019 §30 step 2: learned per-image (σ, c) predictor and its loss-table interpolation. | `test_predictor.py`. |
| `recipe_head.py` | 019 §31 RecipeNet v2: per-image hand-tuned H recipe numbers (t_d, bias, OIS gain, pivot, dr) from the ×4 maps + gyro; never intrinsics. | `test_recipe_head.py`. |
| `chain.py` | 019 §32: ChainModel, RecipeNet + (σ, c) predictor + e1 refiner around a frozen DRUNet; the 1-stage pipeline differentiable in (σ, c) with fixed CG iterations. | `test_chain.py`. |
| `hprime.py` | 019 §32 joint training: the corrected crop operator H′ as a differentiable torch function of RecipeNet's 10 outputs (port of r27.operator → s30 crop_op, exact centre shift), plus its per-record Geometry. | `test_hprime.py`: numpy reproduction on 20 crops (zero, true and t_d = dr = 0 corrections), per-field finite differences, so3_log round trip. |
| `kernel_set.py` | 019 §33: the gyro kernel per H/8 cell as a set of trajectory displacements weighted by trapezoid weight × P(inside exposure given RecipeNet's t_d scale), its SAB→PMA encoder (vendored psistar blocks), the KAM modulation, the GyroDeblurNet add-on via forward hooks (arm B frozen published weights, arm A from scratch), and GyroDeblurNet's B6-fair and clean fields on a window. | `test_kernel_set.py`: mass sums and indicator limit, window margin, flat-score PMA = mass mean, trajectory = hprime inside the exposure with gradients, step-0 bit-identity (random and published weights), KAM identity, curriculum ramp, NLL kept out of the aux calibration. |
| `tiles.py` | 019 §32 GT-side tile loss mask (user 1 Nov): the true-correction residual per 32² frame tile (stored at data generation) and the window keep mask at τ = 1.0 σ_n. Kept outside training/ so the gate closures stay as audited. | `test_tiles.py`; module wiring in `test_training_full_joint.py`. |

`__init__.py` is a package docstring only. The scalar dense reference in
`tests/conftest.py` backs the analytic interpolation and dense-solver comparisons.
Add a component only when its experiment and dedicated acceptance test are defined.

`examples/s36_mps_feasibility.py`: §36 RecipeNet-only CPU/MPS/hybrid mechanics and timing,
with native-path calibration loss and frozen-backbone verification (`tests/test_s36.py`).

`examples/s37_recipe_isolation.py`: §37 paired RecipeNet fitting, fully rebuilt fresh-corruption
inputs, final-checkpoint evaluation and gradient-conflict diagnostics (`tests/test_s37.py`).

`examples/s38_one_frame.py`: §38 single-frame calibration/MSE fitting controls,
analytical output reachability and native-path finite-difference gradient audit
(`tests/test_s38.py`).

`examples/s39_matched_exposure.py`: §39 matched per-frame exposure for calibration/NLL
versus plain MSE, reusing §37 native-path evaluation and recording paired prediction
responsiveness (`tests/test_s39.py`).

`examples/s40_multi_corruption.py`: §40 equal-update single/four-corruption training,
consistent full-frame preprocessing and new-draw development gate (`tests/test_s40.py`).
`s37_recipe_isolation.fresh_item` accepts an explicit perturbation for this rebuild;
its default preserves the original §37 behavior. §39 training/summary helpers accept
explicit configs and arm names while retaining their original defaults.

`examples/s41_component_ablation.py`: §41 fixed-head output isolation, with exact
gradient masking (`tests/test_s41.py`).
`examples/s42_record_transfer.py`: §42 additional-record selection excluding known
scene-component/gyro-start matches and fixed-head evaluation (`tests/test_s42.py`).

`examples/s43_timing_control.py`: §43 timing-only supervision and fixed-endpoint
comparison on cached development records (`tests/test_s43.py`).

`examples/s44_compute_smoke.py`: §44 portable smoke payload, CPU/device preprocessing
and gradient parity, batch-16 throughput (`tests/test_s44.py`). §37's rebuild helper
now accepts an explicit device, default CPU. GPU path requires the proposed smoke.
`jobs/s32_fast/job_s44_smoke.sh`, `s44_smoke.json`, `launch_s44_reviewed.sh`: reviewed
smoke-only job with setup/execution timeouts and a separate local wall-clock watchdog.
The shared bootstrap can skip the unused DRUNet download (default unchanged).

`examples/s45_broader_pilot.py`: §45 equal-budget MPS training on 16 versus 48
contents, three extra CPU/MPS preprocessing checks, and fixed new-record screens
that cannot pass on a single positive outlier (`tests/test_s45.py`).

`examples/s46_support_parity.py`: hardware audit of canonical CPU support masks
for MPS preprocessing. Exact mask agreement remains mandatory (`test_s44.py`);
§45's selection replay verifies original data hashes and writes to a new directory.

`src/gyrorestore/native_adapter.py`: image-conditioned SAB/PMA tokens mapped to
bounded residuals on the eight ordered native motion-field segments; exact zero
initial residual, with tests for bounds, gradients and set permutation invariance.
`examples/s47_joint_native.py`: §47 joint field/image-supervised local training,
frozen GDN, explicit zero-field ablation, cached training/development separation.
`tests/test_s47.py`: coarse trajectory sampling preserves pixel units and derivatives.
`examples/s47_joint_native.py --expanded`: §48 all eligible original training
records plus rebuilt draws, sampled uniformly by content; `--detail` is §49's
pre-pooling image feature encoder. Both variants remain checkpoint-compatible
through the saved `detail` configuration.
`examples/s48_native_attribution.py`: fixed-endpoint RecipeNet removal with PMA
recomputed on uncorrected gyro; residual cap diagnostics. `s48_training_probe.py`:
fixed-stride original-training field probe to distinguish fitting from transfer.

§50: `examples/s50_joint_finetune.py` implements the matched three-arm partial
backbone adaptation; `examples/s50_real_development.py` prepares calibration-only
real frames and saves full-frame comparisons. `tests/test_s50.py` checks rectangular
field units, the parameter allowlist, real split exclusions, and baseline anchoring.

§51: `examples/s51_astra_edits.py` scopes Astra's mass-aware SAB inference edit to
one encoder; default inference and checkpoint tensors remain unchanged.
`s51_evaluate.py` tests this and half-output weight edits on existing native and
CG/DRUNet/refiner branches; `s51_summarize.py` aggregates paired development
results and saves blinded real comparison strips. `tests/test_s51_astra_edits.py`
checks mass-measure invariance, uniform parity, invalid inputs, and restoration
of the original methods after nested contexts and exceptions.

§52: `src/gyrorestore/unified.py` connects RecipeNet, native ordered-field PMA,
GDN, a frozen gamma-domain DRUNet with learned convex trust, and a fresh linear
RGB refiner in one differentiable module/state dict. It owns the image-space
conversion and hybrid-device transfers. `examples/s52_unified_train.py` trains
the full chain and a matched zero-field control, then reloads complete checkpoints
for stagewise and real-calibration evaluation. `tests/test_unified.py` verifies
identity, analytic gamma conversion, gradients, physical displacement units,
real baseline anchoring, and checkpoint round trips.
`unified.load_unified` verifies the complete artifact hash and reconstructs all
components without requiring the original initialization checkpoints.

§53: `examples/s53_component_audit.py` verifies raw optimization logs, tensor
changes, and fixed same-mask component-removal diagnostics without mutating the
source checkpoint. `examples/s53_fit_trust.py` fits only the denoiser blend on
existing training data and verifies that every other tensor remains unchanged.
`tests/test_s53.py` checks exception-safe ablation restoration, paired summaries,
and scalar fitting against an analytic constrained optimum.

- `examples/s54_staged_chain.py`: registered complete-draw component schedules,
  frozen-backbone training, fixed fit/development probes, verified post-stage caches,
  independent post-only control, optimizer checkpoints and endpoint integrity checks.
- `examples/s54_summarize.py`: exact paired endpoint and learning-curve summaries;
  distinguishes our motion modules' contribution from independently trained post-processing.
- `tests/test_s54.py`: complete draw coverage, disjoint optimizer groups and unchanged
  frozen parameters, active-label normalization, and exact paired case matching.

- `examples/s55_interface_audit.py`: read-only hooks on the actual trained DRUNet
  input/output, independently checks gamma and sigma conversions with NumPy and
  records real calibration input-range/noise-floor diagnostics without tuning.

- §56 `pma_chain.py`: original model-based one-stage chain with independent
  trajectory-description PMA (refiner conditioning) and exposure-reweighting PMA.
  Four explicit arms preserve RecipeNet, sigma/c prediction, frozen DRUNet and refiner.
- `spatial_blur.py`: observation-pixel exposure weights, exact transpose and normal
  diagonal, implicit derivatives for pose and weight corrections; legacy physics
  files remain unchanged. Masks and operator-derived noise diagonals are stop-gradient.
- `test_spatial_blur.py` / `test_pma_chain.py`: independent dense interpolation/solve
  references, baseline parity, branch gradients/isolation, padding, checkpoint reload.
- `examples/s56_dual_pma.py`: MPS mechanics/cost smoke and registered matched four-arm
  pilot, fixed training/scoring masks, convergence checks before updates, external
  frozen-DRUNet checkpoint reference, and endpoint component-removal diagnostics.
- `native_adapter.py`: earlier native-field residual PMA and its image-conditioned
  trajectory encoder; covered by `test_native_adapter.py` (not the §56 CG operator).
- `unified.py`: earlier native GDN/DRUNet/refiner chain and shared patch trajectory
  geometry; covered by `test_unified.py`. §56 reuses only `trajectory_grid`.
- `examples/s56_verify.py` checks checkpoint reload scores, matched draw sequences,
  fixed evaluation pixels and parameter changes in each enabled/disabled PMA pool.
  `examples/s56_summarize.py` retains paired results, limits and artifact hashes.

- §57 `examples/s57_output_filters.py`: reproducible numerical post-filter sweep
  on the exact original20-scene real-development gallery; preserved source hashes,
  normalized display-RGB units, reflected spatial/spectral boundaries, fixed input
  flat-region mask, pinned frozen DRUNet post-filter and per-output provenance.
- `examples/s57_filter_gallery.py` / `.html`: offline linked crop/wipe viewer,
  all-strength overview, decoded-image validation and exported contact sheets.
  `tests/test_s57.py` checks constants/channel isolation, guided-filter analytic
  reduction, spectral identity/boundaries and DRUNet normalized-unit dispatch.

- §58 `examples/s58_sampling.py`: isolated real-development crop diagnostic for
  subpixel box quadrature and denser temporal exposure integration. Reuses the
  legacy operator's exact transpose and frozen gamma-wrapped DRUNet; does not
  change the trained chain. `tests/test_s58.py` independently checks sampling,
  transpose, DC preservation, identity smoothing and temporal aliasing recovery.

- `operator_constraints.py`: fixed full-image grid, pixel-squared trajectory trust
  and exposure transport penalties relative to detached nominal gyro geometry.
  `tests/test_operator_constraints.py` verifies analytic translations, gradients,
  symmetric reweighting, homogeneous scale invariance and CPU/MPS transfer.
- `wiener.py`: matrix-free spatially varying quadratic inversion with the exact
  forward/transpose pair and visible CG convergence. `tests/test_wiener.py`
  checks an independently constructed dense grid-sample matrix and identity.
- §59 `examples/s59_displacement.py` runs the matched operator-only training pilot;
  `examples/s59_wiener.py` runs real and matched synthetic inversion controls.

- `histogram_psf.py`: pools central-grid gyro displacements into a single PSF,
  preserving exposure mass and sampling/convolution sign; implements padded FFT
  linear convolution with exact transpose. `tests/test_histogram_psf.py` checks
  dense spatial convolution/transpose, translation orientation and no wrapping.
- §60 `examples/s60_histogram.py`: full-frame real-monitor global-histogram
  comparison with frozen DRUNet, separate frozen refiner and Wiener inversion.

- §61 `examples/s61_ringing.py`: matched varying/frozen-local/global-histogram
  comparison on fixed strong-ringing monitor regions; `s61_verify.py` validates
  convergence, images, links and provenance. `tests/test_s61.py` independently
  checks center-path preservation and translation-only operator equivalence.

- `spectral_operator.py`: differentiable linear-RGB forward render on fixed interior
  regions and fully valid, directional Hann-patch log-PSD supervision.
  `tests/test_spectral_operator.py` checks analytic translations, NumPy FFT parity,
  finite-difference gradients, direction sensitivity and existing operator parity.
- §62 `examples/s62_operator_spectrum.py`: matched calibration/pixel/PSD operator-only
  pilot with frozen downstream chain and label-corrected trajectory/render metrics.

- §63 uses `s62_operator_spectrum.py --target matched` for exact-render
  supervision and `s63_operator_probe.py` for a paired, texture-independent
  Monte Carlo estimate of masked operator Frobenius error.

- §64 `examples/s64_direct_operator.py`: paired per-record optimization of physical
  correction parameters and optional bounded global temporal exposure weights.
  `tests/test_s64.py` checks bounds/zero OIS and recovery of an analytic subpixel
  translation. `s64_restore.py` evaluates frozen one-stage restoration with
  predictor outputs held at nominal values per record.

- §65 `examples/s65_strong_blur.py`: strong-ringing 2515/3568, exact-render
  clean/noisy observation controls with unchanged reference operator/masks and
  fixed one-stage settings; retains solved/denoised/refined intermediates and
  independent Wiener sweeps. No new production numerical module.

- §66 `examples/s66_forward_check.py`: full channel-wise HX−Y maps and residual
  statistics on original PNG pairs versus augmented cached observations, with
  masks/quantization explicit. `s66_verify.py` checks independent dense image-
  operator rows via actual matrix multiplication and reports encoding hypotheses.
  `tests/test_s66.py` validates RGB translation/zero-extension rows analytically.

- §67 `examples/s67_residual_attribution.py`: saves tensor-only forward evidence,
  clean-camera sensitivity variants, full-frame seeded observation replay and
  ordered processing increments. `s67_bundle.py` provides a checksum-verified
  portable loader, RGB statistics and an explicitly exploratory quantization
  screen; `tests/test_s67.py` checks independent arithmetic and integrity cases.
  `s67_summarize.py` adds post-audit full-frame context without changing masks;
  `s67_verify.py` verifies all saved operators, partitions, sources and closures.

- §68 `examples/s68_controls.py`: frozen stage-count/schedule settings, exact
  seeded Gaussian observation control and reference-only artifact measurements.
  `tests/test_s68.py` checks noise/masks, analytic error and independent NumPy
  Fourier updates for the declared1/4/8-stage paths. `s68_fixed_h.py` reuses saved
  camera H and existing `restore_pnp`, with frozen gamma-wrapped DRUNet only.
  `s68_report.py` verifies all saved intermediates, metrics and case checksums,
  compares endpoint-controlled and original-start baselines, and builds a gallery.
  `s68_cpu_check.py` performs separately registered post-primary CPU float64
  re-solves of affected first data steps; retains its failed precision screen.
  `s68_verify.py` seals/checks the portable artifact without original datasets,
  verifies snapshots, case hashes, CPU-screen outcomes, PNGs and gallery links.

- §69 `examples/s69_controls.py`: independently controlled rho/sigma floors,
  eight-stage recurrence using the existing CG solver, and frozen-stencil CPU
  arithmetic reference without reinterpolation. `tests/test_s69.py` checks dense
  solves, exact original-path parity and scalar-assembled fixed-stencil matrices.
  `s69_fixed_h.py` freezes/runs the precision-first experiment; `s69_report.py`
  retains failed regularization gates and all intermediate measurements.
- §70 `examples/s70_controls.py` / `tests/test_s70.py`: enforce monitor-only scope
  and the exact first-stage/one-stage schedule equivalence. `s70_real.py` runs
  full-frame restoration on20 existing real monitor scenes, `s70_score.py`
  computes locally pinned NR metrics as jobs finish, and `s70_report.py`
  presents paired descriptive statistics and previously fixed crops.
  `s69_s70_verify.py` seals/checks either portable artifact without the datasets.

`examples/s70_metric_correction.py` preserves original S70 scores and recomputes
NIQE using the locally cached default MATLAB parameters; inference is unchanged.
