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

## Note — 20 September 2026: the 33-versus-129 result, revisited

Appended, changing no outcome and no acceptance rule. The rows above stand as recorded.
This note adds what later measurements say about the temporal arm's recorded anomaly,
that 33-pose inference beat 129-pose despite 129 matching the observation renderer.

**The knee is corroborated independently.** A separate forward-residual sweep on training
cases finds the operator's agreement with the dataset renderer saturating at roughly two
pixels between consecutive samples, which on these paths is 19 to 43 poses. This protocol's
own `forward_rmse` shows the same saturation — 0.010015 at 33 against 0.010000 at 129,
where 0.01 is the injected noise. Two measurements of different quantities, on different
data, by different routes, place the knee in the same position.

**The deficit reproduces, and generalises on SSIM.** Replicated at this protocol's configuration
— eight stages, sigma .01, cap300, fixed IRCNN at multiplier 1 — on the first twelve training
ids in ascending order, a rule fixed before the run. **Every figure below is provisional.** The
restorations were produced by a reimplemented renderer that differs from this protocol's own
`natural_feasibility.render` in edge handling, which the configuration line above does not
capture; the effect being measured is small enough — 2.27% of the noise floor — that the
difference is not obviously smaller than it. A matched re-run through the protocol's own
renderer is queued as `examples/pose_density_deficit.py`, and these numbers will be replaced
from it in a further dated note that says what changed. On 000001, shared with this protocol,
the arm difference reproduces to 0.016 dB and 0.0004 SSIM. Across the twelve, SSIM favours 33
poses in 12 of 12, mean +0.0240, sign test p=0.0002.

**Over-fitting is excluded as "129 over-fits and 33 does not", and the measurement points
elsewhere.** Scoring both restorations under the 129-pose operator that generated the
observation, on the mask common to both arms, the residual gap favours 129 in 12 of 12,
mean +0.000227, sign test p=0.0002 and paired t=12.3. So the denser arm fits the true data
*better* while scoring *worse*: the data term separates the arms in the direction opposite
to quality. The gap is real and small — 2.27% of the floor, against the 14-26% a genuinely
worse solution shows — and both halves are needed to state it honestly.

**Leading interpretation, untested.** Both arms fit *below* the injected noise: 33 by 9.5%,
129 by 12.4%. Residual below the noise level is the noise realisation being fitted, so both
over-fit and the more accurate operator over-fits more. That is the data term being
over-weighted rather than a prior-side effect, and it connects this anomaly to a separate
finding — that the assumed sigma understates measurable forward-model error by 1.4x to 6.0x
on every training case examined — rather than standing apart from it. The mechanism: at a
fixed sigma, a more accurate forward model drives the residual further below what the noise
allows, because less model error stands in the way. More accuracy buys more over-fitting
unless sigma is re-derived. This also covers the original anomaly directly, since 129
matches the renderer, therefore carries the least model error, therefore over-fits most.

**The discriminator, not yet run.** If the mechanism holds, raising sigma should help the
129-pose arm more than the 33-pose arm, because 129 sits further past the floor. If it
helps both equally the mechanism is wrong. This belongs with the sigma re-derivation, where
it costs almost nothing.

**Standing of these claims.** The comparison and the case-selection rule were fixed before
the run; the outcome category was not anticipated and the interpretation was formed after
seeing the numbers. The direction is established; the interpretation is not. Nothing here
revises this protocol's acceptance rules or its recorded rows, and its own conclusion —
that improving forward-model accuracy alone is insufficient with a fixed prior and
schedule — remains the most accurate short statement of the effect.
