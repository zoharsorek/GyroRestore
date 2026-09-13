# First iteration: published methods, measured before modification

Update: Protocol 005 now integrates GyroDeblurNet CVPR 2025 as Component 1 and as a separate complete competitor. See [current integration](gyrodeblurnet-integration.md). The DeepGyro results below remain historical suitability evidence.

The operative sequence is now **select → define measurements → reproduce → connect →
measure → change one component → measure again**. Protocol 004 replaces architecture
search as the immediate priority. SOTA is an experimental objective, not a promised outcome.

## Component 1: DeepGyro suitability result

We executed the official DeepGyro `computeRotations` and `computeBlurfield` functions
from revision `65a0c8419a43373dc96a7159f19c00aa147632a3`, with only old-NumPy type aliases
restored inside the isolated process. No neural network is needed for its gyro-to-field
step. No external source was added to the thesis package.

The experiment was specified in Protocol 004 before execution:

| Fixture | Measurement | Result |
| --- | --- | --- |
| Constant 2 rad/s rotation, 20 ms exposure | Maximum sign-equivalent decoded vector error against analytic projection; limit 0.8 px including quantization | **0.0423 px**, passed. Rotation-matrix error 2.01e-10, below 1e-5. |
| Sinusoidal out-and-back rotation during one exposure | Encoded endpoint-field length versus independently sampled full-path extent | **0 px field versus 10.01 px path extent**. The representation misses this blur, as expected outside the straight-line approximation. |

**Decision:** DeepGyro is suitable as the published linear-motion field baseline. Its
decoded field should not be treated as a faithful arbitrary-motion PSF. This does not
reject the paper: its stated short-exposure linear-motion assumption explains the limit.
The 190 ms SSD recording particularly needs this approximation checked. The 2 ms recording
is a plausible candidate, not proof of suitability; its matching IMU/calibration is needed.

The released generator assumes row-dependent exposure timing and sets its sample interval
from readout time. A global-shutter zero-readout case needs an explicit, separately tested
adapter. Its tablet calibration must not be copied into the Blackfly–Yost setup.

The first connected baseline will retain the original encoded vectors and declare any
conversion to spatial line kernels. That conversion needs fixed reference pose, units,
normalization, boundary and mask conventions. Our full-trajectory operator remains a
separately named comparison; substituting it would no longer measure the DeepGyro field.

This is a **core-function suitability check**, not full preprocessing CLI reproduction,
local-image processing, trained DeepGyro evaluation or a SOTA result.

## Component 2 and the conference requirement

DeepGyro is WACV 2019; DPIR is TPAMI. Neither should silently be described as a
CVPR/ICCV/ECCV main-conference paper. Venue policy has been asked explicitly because
the user named DeepGyro and then required tier-1 conferences.

Pending that answer, DeepGyro remains the named candidate. **IRCNN (CVPR 2017)** is the
conference-published non-blind HQS alternative to assess for Component 2. The author's
DPIR repository includes an IRCNN implementation; its method identity is distinct from
DRUNet. Existing DPIR integration remains useful comparison evidence, but journal
publication alone does not satisfy a conference-only rule. No new restorer selection or
training is being silently substituted while that distinction is unresolved.

## Measurement contract

| Object measured | Metrics and reference |
| --- | --- |
| Original Component 1 output | Decoded vector error in pixels against original/reference output and analytic projection, allowing equivalent line orientation. Report quantization separately. |
| Component 1 as an actual blur model | Independent exposure-rendering error; trajectory error; blur length/axis error; directional MTF against accepted physical targets. A correct endpoint vector can still describe the wrong full blur. |
| Component 2 alone | PSNR↑, SSIM↑ and LPIPS↓ on accepted sharp/blur pairs using a known reference kernel; official checkpoint reproduction; solve convergence and runtime. Known/oracle kernels are an isolation experiment, not ordinary inference inputs. |
| Whole pipeline | Same quality metrics using measured gyro and accepted calibration only; compare the input and eligible published baselines. Report per-exposure robustness, end-to-end runtime, memory, failures and valid area. |
| Improvement claim | Paired component-by-component ablations under fixed data, masks, budgets and independent evaluation groups. Protocol 002 controls near-SOTA margins and uncertainty reporting. |

Before every implementation, record: intended behavior, eligible data and split,
independent reference, metric/domain, acceptance threshold, baseline and failure policy.
If reference quality cannot be measured, label the result as diagnostic; do not turn
visual appearance or reblur consistency into a claim of recovered ground truth.

Sources: [DeepGyro paper](https://arxiv.org/abs/1810.00986),
[official preprocessing](https://github.com/jannemus/DeepGyro/tree/65a0c8419a43373dc96a7159f19c00aa147632a3/preprocess),
[IRCNN authors' repository](https://github.com/cszn/IRCNN),
[prospective protocol](../protocols/004-published-baselines.md),
[measured suitability results](../reports/protocol004-deepgyro-suitability.json).
