# Physical-input audit and shuffled control — 13 September 2026

The supplied motion information is useful, but treating its blur operator as exact is
not yet a reliable restoration strategy. All experiments below follow
[Protocol 010](../protocols/010-physical-input-controls.md), committed as `c64b42e`
before implementation and measurement. No training, calibration search or parameter
retuning occurred. All 54 cases completed the forward audit, and all ten restoration
controls completed their numerical solves.

## What the source audit establishes

| Item | Evidence and consequence |
|---|---|
| Index-to-image mapping | The authors associate sorted image n with starting-index line n. Their wording does not unambiguously distinguish zero-based array indices from one-based text lines. We retained the zero-based Python interpretation and did not search offsets. |
| Timing | Raw integer timestamps are strictly increasing. Median interval is 4.756458 ms, approximately 210.24 Hz; the 12,065 records span 57.403 s. The 54 selected 11-sample windows span 47.564166–47.564948 ms, versus nominal 50 ms in the paper. This is a timestamp-span discrepancy, not proof that the exposure metadata or paper is wrong. No rescaling was applied. |
| Intrinsics and crop | Original 4KRD focal lengths 2139.03493 / 2133.82853 pixels; subtracting crop origin (320,180) gives principal point (640,360). The entire released 1280×720 image is retained. Exact original-generator crop parity is tested. |
| Motion representation | Eight consecutive full-image-pixel displacements on a half-resolution grid reconstruct nine midpoint-referenced poses. The grid spacing does not halve displacement units. All three axis signs now have independent Rodrigues tests, in addition to crop, trajectory-order, inverse-warp and adjoint checks. |
| Interpolation | The released generator uses its particular linear interpolation/sample-skipping rule. The paper describes cubic splines. We preserve the published code and disclose the difference; these are not silently interchangeable implementations. |
| Gyro perturbations | The authors explicitly state the generator produces unperturbed fields and omits a perturbation routine. Their network refines erroneous gyro features using the image. Our physical branch reuses the deterministic generator/decoded input, not that learned feature refinement. Exact released perturbation realizations remain unavailable. |
| Photometry and noise | Linear sRGB is appropriate for physical averaging. Published synthesis adds saturation and signal-dependent camera noise; our current scalar Gaussian noise .01 is a transferred approximation. Nine trapezoidal poses also approximate the denser synthesis trajectory. Moving objects cannot be explained by one camera-rotation operator. |

Sources: [authors' dataset and generator instructions](https://github.com/hmyang0727/GyroDeblurNet/blob/ff8beec5d0af6e8e132bbff1db19ce46247ce869/README.md),
[pinned generator](https://github.com/hmyang0727/GyroDeblurNet/blob/ff8beec5d0af6e8e132bbff1db19ce46247ce869/generate_camera_motion_field.py),
[paper, §§3.1, 3.3, 4.1](https://arxiv.org/html/2404.00916v3).
The table combines source statements with explicitly labeled local measurements and
implementation checks. It does not establish calibration for our real cameras.

## Forward-model audit: all 54 available cases

For each case, render the paired sharp image through five operator hypotheses and compare
the predicted blur with the observed blur. Use full-image linear luminance and one shared
support intersection per case, including the cyclic-next-ID field (54 wraps to 1).
These are **forward residuals**, not restored-image quality or noise estimates.

| Motion hypothesis | Mean per-image forward RMSE, range 0–1 |
|---|---:|
| Clean regeneration under assumed index convention | .030714 |
| Released matching field | .034239 |
| Uniform center trajectory | .036348 |
| Cyclic shuffled released field | .051315 |
| Identity | .090670 |

Clean regeneration has lower RMSE than the released field in **49/54** cases. Released
matching motion beats uniform in **43/54**, shuffled in **52/54**, and identity in **54/54**.
These are descriptive counts on an availability-selected subset; no significance claim
or method selection follows. Clean/released incremental-vector distance averages .9143
pixels across cases, with a maximum individual vector discrepancy of 3.2685 pixels.
This is not kernel-ground-truth error. Shared support averages 89.73% of the full image.

The clean-field advantage is consistent with input-motion error contributing to the
likelihood mismatch. It does not identify which errors matter, prove the assumed indexing,
or exclude saturation, dynamic objects, quadrature, camera noise or denoiser mismatch.
The report's `exposure_seconds` field denotes measured gyro-window span; the true synthesis
exposure convention remains unresolved.

[Per-case audit](../reports/protocol010-input-audit.json) includes slice indices/spans,
all regional forward scores, vector discrepancies, failures and source/input hashes.
[Summary](../reports/protocol010-input-summary.json).

## Restoration: matching versus shuffled motion

ID000001 uses ID000002's field for the shuffled control. The likelihood and scoring support
was recomputed for all controls: **829,029 pixels (89.9554%)**. All methods were rerun;
previous masks and outputs remain intact. The compared learned-IRCNN methods share the
same pretrained denoisers, eight frozen penalty multipliers, eight stages, noise .01,
CG cap300 and rtol=1e-5.

| Learned IRCNN motion input | PSNR (dB) | SSIM |
|---|---:|---:|
| Matching spatial field | 22.518 | .410353 |
| Uniform center trajectory | 21.720 | .408449 |
| Identity | 22.230 | .562549 |
| Shuffled field | 20.325 | .367082 |

Matching motion gains **2.193 dB / .04327 SSIM** over shuffled motion. It also improves
both metrics over uniform motion on this case. However, identity has higher SSIM.
Blurred input scores **22.173 / .543362** and the original network **28.979 / .827931**
on the exact same mask, using float linear-luminance scoring without additional clipping.
These scores are separate from the official byte-RGB benchmark protocol.

Thus the motion input carries useful information, but physical deblurring still reduces
SSIM relative to the input and trails the original network. The ten-control report also
retains fixed/shared IRCNN and DPIR, center/periphery metrics and numerical diagnostics.
All controls pass convergence; that gate does not establish quality. This inspected image
cannot establish generalization, novelty or near-SOTA performance.

[Restoration report](../reports/protocol010-shuffled-profile.json) ·
[Input/original-network scores on identical support](../reports/protocol010-common-mask-baselines.json).
The saved mask remains beside predictions on the SSD; its checksum is in both reports.

## Next experiment and unresolved prerequisites

Use separate development pairs with known camera motion to isolate the error sources:
first exact motion with matched simple noise, then gyro perturbations, then temporal
approximation, saturation and moving objects. Preregister each controlled comparison
before changing the model. Retain both restoration metrics and forward consistency;
require quality gains over the strongest fixed/shared baseline without numerical failures.
Do not estimate a noise sigma from the benchmark residuals above or optimize its timing.

Before further benchmark claims, confirm the authors' indexing/exposure convention and
perturbation provenance, acquire the remaining 586 complete triples, and establish
independent scene/motion groups. The existing download refusal has not been bypassed.
A full physical sweep still requires roughly 30–55 Mac hours; a single-case shuffled test
does not replace it. Real-camera calibration remains a separate transfer-validation gate.

## Repository validation

376 tests pass, including external published-weight tests, with 100% first-party statement
and branch coverage. Lint, formatting and diff checks pass. New/changed production modules
have dedicated tests and a code-map justification. One initial numerical test incorrectly
required exact zero for floating projection; its independent zero-motion threshold is now
1e-10. A repository check also caught the initially missing code-map entry; that is fixed.
[Validation record](../reports/protocol010-software-validation.json).
