# Protocol 011 — training-data intake and controlled development

Declared 13 September 2026 before inspecting training images or restoration outcomes.
Use GyroBlur-Synth training assets; never select or tune against its test images.

## Acquisition and split gates

The public embedded folder listing exposes IDs 000001–005500 in sharp/avg_blur/sat_mask,
while the paper reports 14,600 training pairs. Treat that as an unresolved listing/release
coverage discrepancy, not proof of a complete release or a change in the paper.
Acquire a fixed 64-case intake pilot from the visible intersection: integer IDs
1 + floor(i*5499/63), i=0..63. Freeze the exact list and remote IDs before transfer.
Selection is independent of image appearance, quality or method results. Record every
failure, asset checksum and image specification. Do not replace failed downloads with
convenient alternatives. Preserve raw integer training gyro and the provided index file.

Do not designate random image IDs as independent train/validation examples. Inspect
source-scene metadata and duplicate/near-duplicate content before assigning splits.
Group common scenes and overlapping source frames together; group overlapping gyro
windows and use disjoint trajectory intervals. Unknown scene lineage remains an explicit
validation blocker, rather than a claimed independent holdout. Freeze final group IDs,
asset hashes and train/validation assignments in an amendment before restoration runs.
A 64-case pilot is not the full training release or a statistically powered study.

## Planned controlled experiment, conditional on the split gate

Use full natural-image extent and global intrinsics. Generate observations with an
independent renderer; preserve known point trajectories and exact generation settings.
First verify implementation parity on analytic motion fixtures, then distinguish an
exact-discrete-operator track from a denser independent-renderer approximation track.
Never call an approximate nine-pose model the exact generator of a denser observation.

Fixed baselines: published frozen IRCNN with original schedule, shared multiplier 4,
and published frozen DRUNet/DPIR. Eight stages, noise sigma .01 in the matched Gaussian
track, CG cap300, rtol=1e-5, atol=1e-10. No training in this diagnostic stage.

Primary numerical acceptance: all outputs finite, every data solve converged, independent
float64 operator parity <=1e-10 on small fixtures, relative adjoint error <=1e-5 in float32.
Retain every failed case with its failure and input-fallback score. Do not loosen tolerance.

Primary restoration measures: mean per-image PSNR/SSIM and paired differences from the
blurred input; full common support plus predefined center/periphery. A matched-case
baseline gate requires at least one preregistered fixed baseline to improve mean PSNR
by >=1 dB and mean SSIM by >=0, with no numerical failures. Report each baseline, not only
the passing one. This is an engineering threshold, not a SOTA criterion. Independent
scene/motion groups and their sample size must be frozen before confidence intervals.

Mismatch grid, one factor at a time relative to the matched case:
- Input-gyro additive axis-wise Gaussian error: std 0, .005, .02 rad/s.
- Input-gyro time offset: 0, 1, 5 ms, requiring observed trajectory coverage.
- Temporal model approximation: 9, 33, 129 poses against a fixed dense reference;
  keep the renderer and reference unchanged across operator comparisons.
- Signal-dependent noise, saturation, moving objects: require a separate amendment
  specifying the exact synthesis recipe, severity levels and assets before execution.
  Released raw training blur is not an already noise/saturation-processed test pair.

Diagnostic outputs: PSNR/SSIM loss from matched control, forward RMSE, motion discrepancy,
convergence failures and resource cost by severity. Do not estimate sensor noise from
forward residuals. Negative findings are results, not reasons to change the grid.
No new method, trained parameters or favorable severity selection from test outcomes.

The fixed pilot and initial grid do not authorize incomplete later degradation recipes.
Those must be made equally concrete before their implementation.

Sources: authors' public README and train.py; pinned GyroDeblurNet revision
ff8beec5d0af6e8e132bbff1db19ce46247ce869; arxiv.org/html/2404.00916v3.
