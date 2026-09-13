# Benchmark continuation and solver diagnosis — 13 September 2026

Latest follow-up: [physical-input audit and shuffled control](physical-input-audit.md).

The original GyroDeblurNet baseline completed **54 available full-resolution examples**
on MPS: mean RGB PSNR **27.1158 dB**, SSIM **.759809**, zero execution failures.
This availability-selected subset is not the complete 640-case benchmark. Downloading
resumed successfully, then Google Drive again refused public transfers. Verified assets
remain on the SSD. No published reproduction or near-SOTA claim is supported.

## Component 1

All 54 released CMFs pass the previously fixed .001-pixel projective reconstruction gate.
The largest residual is **2.01133e-6 pixels**, evaluated across every released grid point.
This establishes representation consistency, not accuracy against true camera motion.
Raw-gyro alignment, exact injected perturbations and independently verified calibration
remain unresolved. Neither a clean-gyro reconstruction nor the released noisy input
should be mislabeled ground-truth motion.

## Component 2

[Protocol 009](../protocols/009-solver-diagnosis.md) was committed before development
experiments. Its first-stage study contains 243 solves across three independent procedural
seeds, three image sizes, three penalty multipliers, three budgets and CPU/MPS precision
tracks. Each budget has 81 solves:

| CG budget | Failed solves | Maximum iterations used |
|---|---:|---:|
| 100 | 9 | 100 |
| 300 | 0 | 104 |
| 1000 | 0 | 104 |

The tolerance stays rtol=1e-5, atol=1e-10. An independent dense SciPy renderer agrees
within 1e-10. Our float64 CG and SciPy CG take the same iteration counts on these small
reference problems. At cap300 their mean is 30.56 iterations; diagonal preconditioning
increases it to 45.78. There is no measured reason to add that preconditioner.
Condition numbers range from 388 to 1557; relative solution error can reach .002 despite
passing the residual gate. Solver residual is not an image-restoration accuracy metric.

A separately preregistered full-stage check then tested all eight stages at full 128×128
extent on the three development seeds. Frozen IRCNN fixed/shared/learned and frozen
DRUNet/DPIR give 12 restorations per budget. Cap100 fails six restorations. **Cap300
passes all 12 restorations and all 96 solves**, using at most 104 iterations. No training,
parameter selection from benchmark quality, tolerance relaxation or production CG
algorithm change occurred. The profile API now accepts and records an explicit budget;
its default remains 100.

The full-stage experiment's two initial invocations stopped before a restoration: first
because the operator factory has no device argument, then because an extra input batch
axis violated the grayscale shape contract. The corrected invocation transfers the
operator explicitly and retains the existing 1×H×W observation shape. These setup errors
are not omitted numerical failures.

The first-stage report retains execution-time source hashes. A later lint-only change
binds loop variables explicitly in synchronous diagnostic callbacks; production solver
code and numerical behavior are unchanged. Dedicated diagnostic tests cover independent
interpolation, ill-conditioned systems, invalid matrices, budget selection and device
routing; actual MPS evidence is distinct from the mocked CPU-CI routing test.

## Evidence and remaining gates

- [54-case original baseline](../reports/protocol008-available54-original.json),
  [frozen manifest](../reports/protocol008-available54-manifest.json),
  [field audit](../reports/protocol008-available54-cmf.json).
- [First-stage study](../reports/protocol009-first-stage.json) and
  [full-stage development check](../reports/protocol009-full-stage.json).
- Preserve the historical cap100 full-image profile. A separately declared cap300
  full-image profile tests whether the development convergence result transfers to 720×1280.
- Acquire the remaining 586 complete triples before complete-benchmark comparison.
  Freeze independent scene/motion groups and finish provenance checks before confidence
  intervals or comparative claims. Use the full image, with fixed center/periphery reports.
- Add shuffled-field controls and complete the physical sweep only after feasibility is
  measured. Keep RGB original-network scores separate from grayscale physical-model scores.
- Real recordings remain transfer tests without a paired sharp reference; they cannot
  establish PSNR/SSIM improvement or SOTA. Further training remains deferred.

## Software validation

364 tests passed, including external published-weight tests, with 100% first-party
statement and branch coverage. Lint, formatting and diff checks passed.
[Validation record](../reports/protocol009-software-validation.json).

## Full-resolution cap300 outcome

All nine controls completed on ID000001 at 720×1280 with unchanged tolerance and
frozen parameters. This is a previously inspected engineering image, not a holdout.

| Method | Spatial PSNR / SSIM | Uniform PSNR / SSIM |
|---|---:|---:|
| Fixed IRCNN | 21.942 / .360533 | 21.156 / .357985 |
| Shared-scalar IRCNN | 22.762 / .439631 | 21.944 / .442439 |
| Learned-penalty IRCNN | 22.485 / .410118 | 21.649 / .408008 |
| DRUNet/DPIR | 22.299 / .491184 | 21.632 / .495546 |

These are common-mask linear-luminance scores. Learned IRCNN with identity motion
scores 22.201 / .562166; blurred input scores 22.145 / .542999. Original GyroDeblurNet
on the identical grayscale mask scores 28.913 / .827609. Thus spatial motion improves
PSNR over uniform motion here, but every spatial physical restoration lowers SSIM
relative to the input and trails the original network. Numerical convergence did not
resolve the model/prior mismatch. Do not infer a novel contribution from this image.

The process peak RSS was 675,282,944 bytes; the maximum MPS driver allocation sampled
at .1-second intervals was 3,329,081,344 bytes. This is not an exact peak GPU memory
measurement. Non-identity methods took about 21–39 seconds each on this shared Mac;
640 cases across eight such methods imply roughly 30–55 hours before overhead and
variation between cases. A complete sweep needs deliberate compute provisioning.

[Full-image report](../reports/protocol009-full-image-cap300.json) preserves per-stage
solves, regional scores, timings, calls, source hashes and resource observations. Its
legacy shuffled-control text says next-field acquisition is pending; this status string
is stale now that 54 fields exist. The shuffled control itself remains unexecuted.
Before a sweep, add that control with a newly frozen common support, verify source
index/perturbation correspondence, and define independent development data for investigating
likelihood and prior mismatch. Do not optimize against this test image's quality.
