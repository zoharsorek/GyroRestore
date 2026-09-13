# Protocol 004: reproduce published baselines before research changes

Recorded 13 September 2026 before the DeepGyro suitability experiments below.
This supersedes the architecture-first sequence. Protocols 002–003 remain the numerical
and scientific acceptance references; their earlier results are historical, not new
confirmatory evidence.

## Venue and selection rule

Use published reference algorithms for the first measured iteration. DeepGyro is WACV
2019, the user's named Component 1 candidate. DPIR is a TPAMI journal paper, not a
CVPR/ICCV/ECCV conference publication. Whether WACV and top journals meet the user's
venue policy is awaiting clarification. Do not silently label either as a qualifying
conference paper. IRCNN (CVPR 2017) is an eligible conference alternative for non-blind
HQS restoration. Current DPIR integration is retained as existing evidence, not discarded.

## Stage 0: bounded DeepGyro suitability assessment

Pin official `jannemus/DeepGyro` revision
`65a0c8419a43373dc96a7159f19c00aa147632a3`. Evaluate its upstream numerical preprocessing
in an isolated process. No full neural checkpoint is needed to assess gyro-to-field
generation. Retain source hashes and any runtime-compatibility changes. Source remains
in the external working checkout, outside the thesis package; no explicit repository
license was found in the inspected tree. This records unresolved terms, not a new grant.

Before choosing it as a usable physical operator, run these predetermined fixtures:

1. Constant Y-axis rotation: 2 rad/s, 0.1 ms sample interval, 20 ms exposure, 12×16
   image, focal length 100 px, centered principal point, identity gyro/camera mapping.
   Compare upstream integrated rotations against independent analytic rotations at the
   actual returned sample times. Compare decoded vectors with analytic exposure-endpoint
   displacements, minimizing over the two equivalent line orientations. Require maximum
   vector error ≤0.8 px, allowing the published integer encoding, and maximum rotation
   matrix Frobenius error ≤1e-5. This is an encoded-field reproduction criterion, distinct
   from the stricter physical trajectory target in Protocol 002.
2. Reversing motion: sinusoidal Y-axis angle, amplitude 0.05 rad, period/exposure 20 ms,
   same sampling and camera. Measure upstream endpoint-field magnitude and independently
   sampled full-path extent at the central pixel. If field magnitude <0.8 px while path
   extent >5 px, flag the representation as unsuitable for that cohort. This is an
   anticipated limitation test, not a claim that all real recordings have this motion.
3. Inspect input conventions: camera/IMU clocks, extrinsic direction, readout time,
   integer field encoding/range and reference pose. Explicitly flag that the released
   generator uses `dt = readout_time / height`; zero readout requires a declared adapter,
   not a fabricated positive readout for a global-shutter camera.

Do not claim completion of SSD processing, the complete original preprocessing command,
or the original network evaluation from these core-function fixtures.

## Stage 1: reproducible component interfaces

Component 1: calibrated timestamped gyro + camera/exposure metadata → original DeepGyro
encoded vector field and decoded pixel vectors. Preserve its original values for the
reference comparison. A vector field is not an arbitrary full PSF.

Bridge: a declared centered uniform line-kernel interpretation of that field is an
adapter, not a learned innovation or an unchanged upstream method. Before use, freeze
reference pose, sign/axis convention, kernel normalization, support/boundary handling
and valid mask. Verify impulse responses and the exact adjoint independently. Quantify
line approximation error against independently rendered motion. Keep the existing
full-trajectory operator as a separate comparator, not silently inside the DeepGyro row.

Component 2: blurry image + known spatial operator/mask + noise → restored estimate
and solver diagnostics. Reproduce the selected published non-blind algorithm first
under its original assumptions; label any spatial-solve or platform adapter explicitly.
No experimental confidence module, novel prior training or nuisance fitting in this stage.

## Measurement contract, before each implementation

| Level | Measurements | Acceptance/evidence |
| --- | --- | --- |
| Component 1 reproduction | Decoded sign-equivalent vector endpoint error in pixels; source-output parity; integration error. | Stage 0 thresholds above; characterize quantization separately. |
| Component 1 physical fidelity | Full-path/reblur error; blur length and axis error; held-out image-motion error; directional MTF. | Protocol 002: renderer RMS ≤1e-3, motion median ≤0.25 px/p95 ≤0.5 px, reliable-band MTF error ≤0.05. Exclude near-zero blur from angle scoring by a rule fixed on development data. |
| Component 2 reproduction | Original checkpoint/evaluator PSNR/SSIM; solver residual/convergence; numeric/device parity. | Official reproduction discrepancy ≤0.05 dB / 0.001 SSIM, or report unresolved; unchanged IDs/domain. |
| Component 2 isolation | Known/oracle kernel PSNR↑, SSIM↑, LPIPS↓; runtime/memory and failure rate. | Compare identical independent reference pairs and permitted inputs. Oracle information is diagnostic only. |
| Whole pipeline | Same image-quality metrics using measured gyro only; relative gain over return-input, published baselines and component controls; exposure-specific robustness; total latency and failure rate. | Freeze IDs/calibration, references, grouping and compute before scoring. Near-SOTA margins remain Protocol 002's named-benchmark criteria. No promise of SOTA. |

Store every reported metric with dataset/split, units/domain, mask, reference source,
aggregation and failure policy. Unpaired SSD images support physical/qualitative
diagnostics, not reference PSNR or a SOTA claim. Neighboring frames are not independent
test groups. Fix evaluation cohorts and their sample sizes before confirmatory scoring.

## Stage 2: improvements only after Stage 1 is measured

Freeze the reference pipeline, change Component 1 while holding Component 2 fixed,
then change Component 2 while holding Component 1 fixed. Finally test their combination.
Each change needs a stated failure mode, a preregistered metric and a matched control.
Venue prestige establishes neither implementation correctness nor present-day SOTA.
