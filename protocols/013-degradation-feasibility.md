# Protocol 013 — remaining one-factor degradation feasibility

Declared before new degradation synthesis or scores. Run only after Protocol012's matched
gate passes. This is an exploratory feasibility subset, not the full Protocol011 study.
Use the first selected ID in each provisional family, 000001 and 005238; images already
reviewed for content, not selected by restoration result. Use only the canonical fixed
IRCNN baseline here to bound compute, without choosing among methods by its quality.
Keep eight stages, sigma .01, cap300 and rtol=1e-5. No training or altered tolerances.

## Temporal approximation

Define a continuous pure-rotation path by spherical linear interpolation between the
original nine midpoint-referenced rotations K^-1 H K. Use 129 uniformly spaced poses
and trapezoidal integration as the fixed independent SciPy observation renderer. Compare
9-, 33-, and 129-pose inference operators against this same observation/reference/noise.
Require rotation endpoints and midpoint identity to be preserved, and independent
rendering/operator parity on small analytic tests before full-image execution. The path
is a defined synthetic ground truth, not a recovered high-rate real-camera trajectory.

## Other one-factor degradations

Use the original nine-pose path for these observations and inference. Gaussian noise
uses seed 160000+ID and std .01; reuse that draw across paired conditions. An independent
noise draw (seed 330000+ID) is used only for the signal-dependent extra variance.
- Matched Gaussian control: y=A x + .01 z, without clipping.
- Signal-dependent noise: y=A x + .01 z + sqrt(a*max(A x,0))*z2, a=.0005,.002.
  The solver still assumes sigma .01, so this deliberately measures likelihood mismatch.
  These are specified diagnostic severities, not fitted Samsung noise parameters.
- Saturation: y=min(g*A x,1)/g + .01 z, g=2,4. Keep x and the solver unchanged.
  This is an exposure/clipping stress test, not a reproduction of RSBlur saturation masks.
- Moving overlay: the central 20%-width/height patch of x translates horizontally from
  -d to +d pixels across exposure, d=4,16. Composite it over the original image before
  each camera warp; at the midpoint the composite equals x exactly. Integer positions
  are rounded to nearest pixel. This is a defined synthetic rectangular overlay, not
  the authors' unreleased COCO motion realization. Reference and camera prior remain x/A.

Use one common support intersection across all camera operators per image. Score the
full extent, fixed center and periphery; report input and restored PSNR/SSIM, forward
RMSE and all convergence failures. Retain input fallback for nonconverged restoration.
Report differences from the matched Gaussian row, and temporal differences against
129-pose inference on the dense observation. No monotonicity or quality improvement is
required: the purpose is diagnosing sensitivity. Do not rank generalization or derive
confidence intervals from these two images. Preserve source/input hashes and every row.

These checks exercise the previously deferred factors; a complete, independently grouped
training/validation sweep and real-camera noise calibration remain separate gates.
