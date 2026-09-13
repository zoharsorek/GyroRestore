# Protocol 002 execution record

This record distinguishes software implementation, simulated validation and physical evidence. Protocol 002's scientific gates and claim thresholds remain unchanged. The implementation uses small flat modules rather than a speculative dataset plugin framework; each module has a dedicated acceptance test and a code-map justification.

## Executed results

**251 tests pass with 100% statement and branch coverage**: 1,307 production statements and 394 branches. Actual Apple MPS tests cover output/gradient/optimizer parity in all covariance modes and device-portable trained checkpoints. CPU-host emulation passes 243 tests, with eight hardware tests explicitly skipped, at the same 100% coverage. Lint, formatting, locked dependency sync, wheel and source-distribution checks pass. Every production module has dedicated tests.

The mounted recording has 681 checksummed, uniquely joined TIFF frames, no orphan images and 271,037 IMU samples. All frames remain ineligible for calibrated restoration because calibration is unknown. The other five regimes are represented in the registry and six-regime fixtures.

Independent curved three-axis simulation gives relative rendering RMS error 3.06e-5 at 16 exposure samples and 7.36e-6 at 128; the 128-sample trajectory p95 discrepancy is 4.12e-5 pixels. The independent reference changes by only 1.55e-8 relatively when increasing its integration density. This validates the declared smooth 24×32 fixture, not arbitrary natural imagery or hardware MTF.

The 4,096-trial small-bias diagnostic gives **0.742% relative covariance error and 95.025% marginal coverage**; coverage standard error across independent trials is 0.115 percentage points. It uses a known sharp affine pilot and does not establish image-posterior calibration or useful learned restoration uncertainty.

| Development result, two procedural evaluation images | Mean PSNR, dB |
| --- | ---: |
| Input | 31.65 |
| Best Tikhonov candidate | 35.36 |
| Best converged TV candidate | 30.53 |
| Best circular Wiener / separable candidate | 26.10 / 26.10 |
| Image-only / gyro-conditioned no-solve controls | 32.05 / 32.02 |
| Best HQS candidate: width 24, six stages | 38.25 |
| Best proximal-gradient candidate: width 12, three stages | **38.39** |

All 12 deterministic candidates converged in the final rerun, including every TV inner solve. TV needed 177–831 outer iterations on these cases. Converged TV under this fixed search did not beat the input; circular Wiener suffers the declared boundary mismatch. These negative results are retained. No baseline is removed or relabeled after seeing quality.

The ordinary three-stage HQS run used 21 H and 24 Hᵀ calls per profiled image; three-stage proximal-gradient used three of each. The tiny screen favors proximal-gradient for follow-up, but eight image updates per learned candidate and two inspected evaluation examples cannot support a research superiority claim. A compute-matched study and stronger image-only/gyro baselines remain necessary.

The known-sharp pilot did not rescue structured weighting in the fixed ordinary-model diagnostic. The measured gyro improved on absent/shuffled motion within this limited distribution; the sign-flip diagnostic is degenerate as explained below. Confidence learning and bounded nuisance fitting are still unimplemented comparisons.

## Apple runtime evidence

Apple M4 Pro, 24 GiB unified memory, CPU one thread, float32, selected three-stage proximal-gradient checkpoint. One warmup and five measured repetitions per case:

| Image size | CPU median pipeline | MPS median pipeline | MPS median restoration |
| --- | ---: | ---: | ---: |
| 256×256 | 86.0 ms | 44.9 ms | 29.0 ms |
| 512×512 | 330.3 ms | 109.7 ms | 67.9 ms |
| 1920×1200 | 3,111.2 ms | **996.2 ms** | 665.0 ms |

The in-memory pipeline includes the image transform, geometry/operator/covariance construction, transfer, reconstruction and CPU output transfer. It excludes file decoding and calibration estimation. Inputs are resized procedural fixtures; these are performance measurements, not real-camera reconstructions. Full-resolution CPU/MPS output disagreement is at most 2.15e-6 and paired PSNR differs by about 1.03e-6 dB on this fixture. All outputs are finite. Global MPS fallback is disabled.

The profiling process's lifetime resident high-water mark reached 2.87 GB; it includes earlier cases and allocator state, and is **not** an isolated GPU/unified-memory peak or a full-resolution training-memory guarantee. Full-resolution training/tiling, benchmark-specific resolutions and external-network profiling still require their own measurements.

Machine-readable evidence: [execution](../reports/protocol002-execution.json), [all development candidates and diagnostics](../reports/protocol002-study.json), [independent physics](../reports/protocol002-physics.json), [device timings/parity](../reports/protocol002-devices.json). Training checkpoints remain local under `runs/protocol002-study-final/`; every training source hash was checked against the delivered production source.

## Workload fixed before development execution

The first architecture screen uses seed 20260913, four procedural training images, two development evaluation images, two epochs, widths 12/24, stages 3/6, and six CG iterations. HQS and proximal-gradient receive the same compact prior, initialization seed, pixel exposure and optimizer. Two additional controls use width 12 and three stages: image-only and gyro-conditioned without the physical solve. This totals ten short training runs and 80 image updates. It is a feasibility screen, not full training, an independent test or a stronger-prior result.

Each deterministic family gets three development regularization candidates. All candidates and convergence results remain in the report. Timings use one warmup and five calls on the same problem, with actual forward/adjoint counts; their scope excludes geometry, covariance construction and transfers. Equal-stage results do not establish compute-matched superiority. The compute-matched study and larger prior remain pending.

The uncertainty diagnosis keeps ordinary-trained weights fixed and varies observed, deterministic, ordinary-model and known-sharp pilots. Known-sharp rows are oracle diagnostics. These rows are not equally tuned/retrained uncertainty comparisons. A separate 4,096-trial test checks the small-error covariance mechanism with independent analytic rendering and a known affine sharp image.

## Findings that changed the next action

- The first TV run with rho=1 did not converge on noise-weighted problems. Investigation identified poorly scaled ADMM penalties and insufficient inner CG accuracy/iterations. Before the final rerun, TV gained normalized residual balancing and explicit primal/dual tolerances. Deterministic controls now run in CPU float64 with a 1,500-outer/600-inner iteration cap. A dedicated scale-invariance test and the analytic solution remain required; all candidates must report convergence. One development case converged in 631 outer steps with every inner solve converged. This is a disclosed development amendment, not a changed scientific acceptance threshold. The earlier screen is retained locally.
- The constant-rate renderer integrates symmetrically around mid-exposure. Negating its angular rate reverses the same path, so the sign-flip control is uninformative. The measured-versus-absent and shuffled controls remain informative within this limited distribution; curved-motion sign sensitivity needs a separate fixture.
- Small-error covariance correctness does not imply useful restoration weighting. Structured covariance was worse than the ordinary/diagonal alternatives in this screen, including when using the sharp oracle pilot. Do not promote it as the thesis's successful novelty.

## External prerequisites

Only capture 120113 is mounted at the supplied location. Its 681 images have checksummed, unique camera joins, but zero frames qualify for calibrated reconstruction: clock mapping/event semantics, intrinsics/extrinsics and radiometry remain unverified. The other five capture paths have been requested. No calibration or sharp reference was invented.

Public benchmark datasets/checkpoints are not present in the inspected data root. The benchmark adapters have fixture validation; official released-checkpoint reproduction, LPIPS, full dataset adapters and confirmatory metrics remain pending asset access and permissions. GyroDVD's modern-skimage compatibility adapter is explicitly not a reproduced legacy evaluator.

G2 hardware MTF/calibration, complete six-capture G0, external-baseline G5 and confirmatory G7 cannot pass from software tests. Freeze A/B remain incomplete. Stronger-prior/full training, confidence and nuisance-fitting comparisons are gated by the appropriate data and validation evidence, rather than treated as completed by this screen.
