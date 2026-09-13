# Protocol 010 — physical-input audit and shuffled-field control

Declared 13 September 2026 before new measurements or implementation. No training,
parameter fitting to test images, gyro alignment search, or tolerance relaxation.
Use the frozen Protocol008 available54 manifest (SHA256
f9dc6f800313b77c2aa71ed0bca3712d59b2cec0183e49fec37b1d52e22501a6).

## Input audit

Read the pinned original generator, dataset instructions and paper. Separate documented
facts from unresolved provenance. Check timestamp monotonicity, 11-sample slice bounds,
exposure durations, crop-translated intrinsics, signs, vector units/order and midpoint.
Use the provided starting indices as zero-based, as the Python generator does, but label
this interpretation unconfirmed if the index-file provenance supplies no convention.
Do not search alternative offsets or conventions against test image quality.

For all 54 cases reconstruct clean CMFs from these raw slices and compare them to the
released CMFs using mean/max per-vector endpoint distance in full-image pixels. Require
released-field projective reprojection <=.001 px; retain failures. Such differences are
not kernel ground-truth errors because perturbation realizations are not supplied.

Use each paired sharp image only for diagnostic forward rendering through released,
clean-regenerated, uniform-center, identity and cyclic-next-ID released operators.
Use full 720×1280 linear luminance, trapezoidal nine-pose integration, and the intersection
of all five operator supports per case. Report masked forward RMSE and fixed regional
PSNR/SSIM. Forward residual is model discrepancy including noise, objects, saturation,
quadrature and possibly gyro errors; it is not a noise-sigma estimate or deblurring score.
No method selection or calibration fit from these diagnostics.

## Restoration control

Repeat the ID000001 engineering profile with a new common-support intersection including
ID000002's released field. Keep all existing nine controls, and add learned-penalty IRCNN
with that shuffled field. All priors, eight stages, sigma=.01, penalties, cap300 and
rtol=1e-5 remain fixed. Reject fewer than two distinct sorted IDs or incompatible geometry.
Keep old reports unchanged: adding a field changes likelihood support and requires reruns.
Save the mask and rescore the existing original-network prediction and blurred input on
this exact mask. Do not compare numbers across different masks without labeling them.

Software gates: source/asset hashes; deterministic cyclic pairing; shared support for
likelihood and metrics; independent known-motion tests; malformed-input rejection;
retained failed solves; dedicated tests for every changed/new production module.
Numerical gate: all eight stage solves converge and output is finite; retain failures.
Quality question: does the matching released field improve PSNR and SSIM over shuffled,
uniform and identity with identical learned priors? Report mixed/negative outcomes.
One inspected image cannot establish significance or a generalization claim.

References: pinned GyroDeblurNet generator ff8beec5d0af6e8e132bbff1db19ce46247ce869;
https://arxiv.org/html/2404.00916v3, sections 3.1, 3.3 and 4.1;
https://github.com/hmyang0727/GyroDeblurNet.
