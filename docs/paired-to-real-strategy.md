# Paired-data learning and real-camera deployment

Decision recorded 13 September 2026, after the successful capture_20251215_120113
execution smoke. Use paired data for supervised learning and reference-based measurement;
use local blurred captures for deployment testing. This extends Protocol 002's existing
tracks. It does not authorize a quality claim from unpaired images or replace its gates.

## Assign each dataset a specific job

| Data | Job | What it cannot establish |
|---|---|---|
| GyroBlur-Synth: sharp/blurred/gyro triplets; 14,600 training and 640 test examples | Primary published gyro baseline, subsequent supervised improvements and complete-pipeline evaluation | Real-camera calibration or NIR-domain performance |
| Sharp training images plus independently generated, known camera trajectories | Isolate Component 1 geometry and Component 2 restoration with known physical blur; vary exposure, noise and calibration error | An official real-blur benchmark result; simulated gyro must be labeled synthetic |
| RealBlur-J/R and RSBlur paired images | Additional image-only restoration comparisons and sharp-image sources for prior adaptation, respecting original splits and permitted uses | A measured-gyro benchmark or known blur operator merely because a sharp/blur pair exists |
| Local SSD images plus Yost gyro | Real-camera execution, numerical stability, fixed qualitative comparisons, sensitivity to calibration and exposure | PSNR/SSIM/LPIPS against true sharp images without accepted references |

Sources: [GyroBlur dataset specification](https://hmyang0727.github.io/GyroDeblurNet/),
[RealBlur release and evaluator](https://github.com/rimchang/RealBlur),
[RSBlur data and synthesis implementation](https://github.com/rimchang/RSBlur).
The RSBlur release explicitly restricts the role of its additional-image collection;
follow that distinction rather than pooling every available file as real training pairs.

Only one official GyroBlur test triplet is currently downloaded in this workspace.
The SSD search did not locate these public training datasets. Their role in this plan
is selected; full acquisition, hash manifests and group audits remain to be completed.

## Keep the two components measurable

**Component 1 — gyro to physical blur.** Initially keep the original generator fixed:
its geometric preprocessing does not require neural training. Compare trajectories,
CMFs and independently rendered blurred images against known motion. For a later learned
correction, define whether it predicts bounded calibration corrections, physical poses
or kernels, and provide supervision/tests for that quantity before implementation.
The full GyroDeblurNet's hidden learned gyro features are not physical-kernel targets.

**Component 2 — non-blind restoration.** First measure the existing pretrained DPIR
baseline without retraining. To isolate it, supply known operators on the controlled
paired set. DRUNet is a denoiser: ordinary deblurring pairs are not automatically its
training objective. Later choices are clean-image/noise denoiser adaptation, or supervised
training of an explicitly defined unrolled restoration model with a blur operator per
example. Freeze that choice, loss, optimizer and budget before implementing the trainer.
DPIR remains a TPAMI baseline; conference-only restorer selection is a separate unresolved
method choice.

**Whole pipeline.** Feed the same blurred image plus deployment-available gyro/calibration
through both components, then compare its output with the held-out sharp target. Also
run the complete original GyroDeblurNet competitor. On datasets without gyro or a known
operator, use an explicitly named image-only method or separately declared kernel estimator;
never pass a sharp-derived oracle kernel as if it were available at deployment.

## Training, validation and testing

1. Preserve official test splits. Build training/development partitions from training
   groups only, auditing source scenes, duplicate sharp frames and overlapping motion
   intervals before assigning IDs. Keep all crops/augmentations of a source in one split.
   If independent scene and motion partitions cannot both be established, document the
   resulting conditional generalization claim rather than calling random frames independent.
2. Use validation groups for hyperparameters, early stopping and checkpoint selection.
   Freeze manifests, transforms, seeds, training budget and model selection before training.
   Run final test evaluation only after selecting the model. GyroBlur test image 000001
   has already been inspected; record that exposure, preserve the official 640-image
   denominator and do not describe the entire split as previously unseen.
3. Preserve `120113` as development/deployment data: legacy work and our smoke have already
   used it. Repeated tuning against its appearance makes it adaptation data. A confirmatory
   camera-generalization claim needs independent held-out scenes/sessions and, for reference
   quality metrics, accepted sharp targets.
4. Public RGB-to-monochrome conversion is an explicit preprocessing experiment; it does
   not recreate NIR spectral response. Keep RGB benchmark and monochrome transfer tables
   separate. Synthetic noise/saturation/exposure settings must be recorded; real sensor
   settings need calibration. Do not call the 2 ms capture ground truth or pair captures
   by filename, and do not reuse local evaluation trajectories for training unnoticed.

## Metrics and acceptance before training

| Object | Primary measurements | Existing gate |
|---|---|---|
| Physical blur | Trajectory error in pixels, independent rendering error; MTF where an accepted physical target exists | Protocol 002 G1/G2, including independent references; source parity alone is insufficient |
| Paired restoration | Dataset-specific PSNR↑ / SSIM↑; add pinned LPIPS↓ with its declared input domain before a perceptual claim | Reproduce published evaluator/checkpoint within 0.05 dB and 0.001 SSIM before comparison |
| Contribution of gyro | Same-pair comparison of full method, no-gyro control, shuffled/wrong gyro and oracle motion as a labeled diagnostic | Correct gyro must improve quality over the matched no-gyro control; mere sensitivity is insufficient |
| Local unpaired deployment | Failures, solve convergence, valid area, runtime/memory, fixed before/after panels, reblur residual and artifact diagnostics | Numerical smoke can pass; sharp-image accuracy remains unmeasured |

Use paired differences and independent-group uncertainty, not a confidence interval
obtained by treating adjacent frames as independent. Apply Protocol 002's near-SOTA
margins only against reproduced eligible methods on the same benchmark and allowed inputs.
No-reference sharpness and reblur consistency can improve while introducing artifacts;
neither substitutes for the paired benchmark. Report all failures with the fixed fallback.

## Execution order

Acquire and audit the primary GyroBlur assets → freeze development groups and metric
fixtures → reproduce unchanged pretrained baselines → establish controlled known-operator
results → freeze a bounded training experiment → train/select on development data →
evaluate paired test and fixed local deployment cases separately.

Before the training step, the remaining Freeze A fields are exact dataset hashes/group
IDs, chosen trainable module/objective, optimizer/steps/seeds, resource budget, and LPIPS
implementation/weights if that endpoint is used. No new training has been run by this
planning update. These fields must be populated before implementation, not inferred from
favorable test outputs.
