# GyroDeblurNet integration — Protocol 005

This implementation replaces the previous literature-only status. It uses the original
CVPR 2025 motion construction and entire original pretrained network. The model-based
branch uses the existing spatial DPIR adaptation (TPAMI); it is a separately named method.

## What is copied and what we wrote

Eight upstream files are verbatim at revision
`ff8beec5d0af6e8e132bbff1db19ce46247ce869`, including `model.py`, `arch_util.py`,
`generate_camera_motion_field.py`, train/test scripts, real-data scripts and README.
`ORIGIN.json` binds every byte by SHA256. The package and source archive include this
manifest and notices. Weights are external and checked against
`2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283`.

The original generator has an unresolved `starting_point = ...`, hardcoded 4KRD
intrinsics and a 1920×1080 grid cropped to 1280×720. We execute its three function
definitions with a supplied starting index of zero, calibrated camera matrix and local
grid. We do not execute its top-level argument parser, synthetic loop or file side effects.
The generator's body and rotation/CMF computation remain original. NumPy einsum supplies
the same contraction as opt_einsum. No modification is written into the upstream files.

The network uses the original width 32, encoder [2,2,2], middle 16, decoder [1,1,1],
16,311,296 parameters. We substitute a local import binding for `arch_util`, without
changing global module imports. Inference passes the measured CMF twice and epoch 100,
matching the original evaluator. Native torchvision deformable convolution is used.
Images must be RGB with height/width divisible by eight; CMFs must be float32 H/2×W/2×16.
No image padding or tile changes are silently introduced by our wrapper.

## Component interfaces

1. **Raw capture adapter:** verified device-clock mapping and exposure event; gyro bias;
   camera-from-IMU rotation; image-domain intrinsics; global shutter, undistorted linear
   grayscale radiometry. Camera/Yost bytes are checksum-checked. Maximum gaps and
   exposure bracketing are checked before interpolation.
2. **Published motion generator:** canonical 11 timestamped samples in rad/s with integer
   nanoseconds. Outputs eight chronological 2-D displacement increments on a half-size
   grid, in **full-image pixel units**, plus nine midpoint-to-time point-motion poses.
3. **Our physical interface:** inverse point poses sample sharp radiance at observation
   pixels. Nine trapezoidal weights sum to one. Bilinear zero extension and a fixed
   all-exposure valid mask define A and its exact discrete adjoint Aᵀ.
4. **Model-based Component 2:** eight DPIR stages alternate a masked data solve with the
   released grayscale DRUNet prior. Outputs include convergence, noise schedule, mask,
   calibration/source provenance and unclipped TIFF.
5. **Separate complete competitor:** RGB image and original CMF → unchanged GyroDeblurNet
   → RGB estimate. Its image-conditioned learned gyro features are not calibrated PSFs
   and are not used as Component 1 output in the physical branch.

For arbitrary calibrated exposures we linearly resample to 11 samples before applying
upstream's eight-increment scheme. This is a declared adaptation, not a faithful claim
about the paper's spline integration or a higher-resolution measured trajectory. Two
milliseconds at 2 kHz contains only roughly four measured intervals. At 190 ms, eight
increments may miss complex motion; compare against the independently sampled full
trajectory before accepting a physical model. Rolling shutter, parallax, object motion,
NIR/RGB domain shift, saturation and uncertain calibration remain model limitations.

## Validation and execution

Protocol 005 was committed as `84f891a` before implementation. Tests cover source hashes,
original-generator crop parity, analytic constant rotation, asymmetric CMF/path
consistency, bracketed short exposures, scalar rendering, exact adjoint, network input
contracts, strict checkpoint loading and fixed-ID scoring with failure retention.
Boundary masks are part of the rendering contract; comparisons use the same declared
support. The optional released-weight test checks response to nonzero gyro and CPU/MPS
numerical agreement. Packaging tests check shipped source and attribution.

The final local suite passed **318 tests**, including the external-checkpoint CPU/MPS test,
with 100% first-party statement/branch coverage (1,582 statements, 456 branches). Lint,
formatting, frozen dependency sync and source/wheel packaging checks passed. These
are local checks; remote CI has not run. See [verification record](../reports/protocol005-verification.json).

The source/checkpoint parity fixture measured zero CMF difference and zero CPU-network
difference against separately loaded original code. Native MPS maximum error was
1.13249e-6 with global fallback disabled. One official 1280×720 sample (`000001`, selected
as the first lexicographic ID before evaluation) scored 28.473134 dB / 0.802558 SSIM.
This does not establish the authors' aggregate result or a thesis improvement.

The reproducible evaluation path is `prepare-gyroblur` → `gyrodeblur`. Preparation
freezes exact matching PNG/NPY stems and hashes. Evaluation streams predictions and
scores, records every expected ID and assigns input fallback on prediction failure.
Asset corruption aborts; partial JSONL results remain available. Aggregate scores are
not emitted for an incomplete run. Exact-match PSNR is represented as null (infinity),
never silently removed from the mean. Timings include transfers and first-call setup,
not a warmed-up throughput benchmark. References are read after inference.

## Remaining research gates

- Download and independently audit the complete 640-case official test split, then
  reproduce its aggregate score. Only the first sample is currently downloaded locally.
- Reproduce matched image-only and gyro competitors under the fixed metric conventions.
  Add LPIPS and grouped confidence intervals before a near-SOTA claim; current runner
  intentionally reports the official PSNR/SSIM pair only.
- Validate each SSD regime's clock mapping, intrinsics/extrinsics, exposure and radiometry;
  confirm transfer completeness for capture_20251215_123513. No calibrated SSD recovery
  is claimed by this integration.
- Evaluate Component 1 with independent trajectory/MTF references and Component 2 with
  known kernels, then compare the complete measured-gyro pipeline. Reblur consistency
  alone does not prove sharp-image recovery.
- Resolve the strict conference-only choice for the non-blind restorer (IRCNN CVPR 2017
  is the documented candidate). Existing DPIR remains a useful published journal baseline.
- Only then introduce and preregister one modification at a time. No novelty or near-SOTA
  result has been established, and original GyroDeblurNet training is not reproduced.
