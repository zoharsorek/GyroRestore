# Protocol 012 — natural-image feasibility before a larger controlled sweep

Declared 13 September 2026 after completing the 64-case intake, before any controlled
restoration scores. This prospectively amends Protocol011's restoration gate: allow
explicitly exploratory numerical/quality diagnosis while authoritative source-scene
lineage remains unavailable. Do not claim independent validation or confidence intervals.
No learned parameters or test-set tuning. The full Protocol011 study remains conditional.

## Conservative grouping and fixed feasibility IDs

The reviewed contact sheet shows repeated street/building backgrounds and pasted foreground
objects. Pixel hashes alone miss this reuse. Conservatively treat all 60 outdoor candidates
(IDs <=005150) as one source-family development group and the four indoor/gallery candidates
(005238,005325,005412,005500) as one reserved source-family group. No candidate gyro window
overlaps between these two families (inclusive 11-sample windows). This visual grouping is
provisional, not authoritative original-scene metadata; the indoor/outdoor domain shift
also makes a four-image reserved set unrepresentative. Keep all assignments fixed.

For a full-resolution feasibility pilot use the first/last ID in each family:
000001,005150,005238,005500. This mechanical selection uses no restoration outcome.
All other candidates remain unused for restoration in this pilot. Freeze their hashes.
Use eight-stage fixed IRCNN, shared multiplier 4 IRCNN and DRUNet/DPIR, sigma .01,
CG cap300, rtol=1e-5 and atol=1e-10 on native MPS. Preserve failures, with input fallback.

## Matched experiment

Construct nine poses from each training gyro slice with the original generator and
crop-translated intrinsics. Render full linear-luminance sharp images using independent
SciPy bilinear interpolation, zero extension, and matching trapezoidal weights. Add
unclipped Gaussian noise std .01 with seed 160000 + numeric image ID. No photometric
clipping: it would violate the matched Gaussian model. This is the exact discrete-model
track; it is not a reproduction of the authors' full blur synthesis pipeline.

Before natural-image execution require independent float64 rendering parity <=1e-10 and
float32 adjoint relative error <=1e-5 on small analytic fixtures. Score full common support
and fixed center/periphery; compare restoration with input on the same mask. Gate:
at least one declared baseline improves mean PSNR >=1 dB and mean SSIM >=0 within each
of the two two-image feasibility subsets, with every solve converged for that baseline.
Report all methods and individual cases. This small gate only authorizes the next
engineering grid; it is not a statistical or SOTA claim.

## Conditional gyro/timing diagnosis

Prepare all operators before scoring, keeping a single support intersection per case
across matched and mismatched conditions. Observation/reference/noise realization stays
fixed. Gyro errors: add the same standard-normal 11×3 draw (seed 230000+ID), scaled by
.005 or .02 rad/s. Timing errors: shift the gyro query by +1 or +5 ms, with true available
sample coverage; do not extrapolate. Match the original 11 query timestamps plus offset,
then use the unchanged generator. Never choose an alignment against test-image quality.

Run these four mismatches only if the matched feasibility gate passes. Report PSNR/SSIM
change from the exact case, true forward discrepancy of the supplied operator, and
convergence failures. No expected direction is imposed on individual examples. The
temporal-resolution and other degradation stages require independent renderer validation
and separate compute-feasibility assessment; this pilot does not establish those results.
