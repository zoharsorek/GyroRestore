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
| Novel modification | Not established | State a falsifiable hypothesis and compare against fixed/shared/learned IRCNN and DPIR under declared compute budgets |
| Near-SOTA evaluation | Not established | Freeze methods before final evaluation; use eligible benchmarks, independent groups and the prospective statistical comparison |

The [completed validation stage](completed-validation-stage.md) records the full benchmark
and controlled mismatch findings. Next, follow the [paired-data strategy](paired-to-real-strategy.md) and
[Protocol 002](../protocols/002-data-and-benchmarks.md). Do not use the previously inspected
public test sample for training. The unpaired SSD captures measure deployment behavior
and reblur consistency; they cannot supply sharp-reference PSNR/SSIM.

A candidate research direction is physically constrained gyro/calibration mismatch.
Learning scalar parameters alone is existing prior art; the current pilot has not shown
that separate stage penalties are better than shared tuning. Choose the next experiment's
metrics and budget before implementing it.
