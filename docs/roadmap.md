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
