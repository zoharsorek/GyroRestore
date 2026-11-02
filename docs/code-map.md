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
