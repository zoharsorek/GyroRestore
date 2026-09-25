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
