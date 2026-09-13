# Protocol 008 — full-image paired benchmark, before further training

Frozen 13 September 2026, before the new full-split evaluation. Follow Protocol 002's
reproduction gates. No new training, parameter search, or center-crop evaluation here.
The previously examined official ID 000001 remains included and is disclosed as inspected.
This is baseline reproduction and development evaluation, not a new confirmatory holdout.

## Acquisition and original-network reproduction

Obtain all 640 test triples from the authors' GyroBlur-Synth Drive release: blurred RGB,
sharp RGB, and released 16-channel motion field. Freeze names, hashes, dimensions and
source IDs. Also obtain the test starting-index file and the pinned raw gyro sequence.
Check index convention, 11-sample bounds, camera crop geometry and field representation.
Do not equate clean regenerated gyro with the released, potentially perturbed CMFs.

Run the pinned original network on complete 720x1280 inputs on native MPS. No resizing,
spatial cropping, test-time augmentation or tile approximation. Preserve all expected IDs;
failed inference receives input-fallback scores and an explicit error. Resume only against
identical source, checkpoint and manifest hashes; completed records are immutable.
Primary scoring: original RGB clip/multiply/truncate-to-byte PSNR and seven-pixel SSIM,
mean per image; no display gamma. Compare to 27.28 dB / .7803 for the paper's reported
setting, at the existing .05 dB / .001 tolerances. Any discrepancy remains unresolved
until asset/setting evidence explains it; never tune test inputs to match the table.

Record CPU-synchronized transfer/inference time, process resident memory and MPS allocator
peak when available, including whether allocator peak is an estimate from observed stages.
Do not equate Mac wall time without warmup to the paper's RTX3090 GPU-only timing.

## Physical-interface gate

Decode the released CMF's eight consecutive displacement vectors into nine positions,
with identity at the midpoint. Fit the corresponding projective point transforms from
a fixed spatial grid using normalized least squares, and check all released grid points.
Require maximum reprojection residual <=.001 pixels. Reject incompatible fields rather
than treating arbitrary neural features as kernels. Verify on original-generator analytic
fixtures and verify reconstructed-field error over the acquired split.

Clean raw-gyro construction uses original 4KRD intrinsics, translated by the documented
(320,180) center-crop origin. This preserves the entire released benchmark image. Compare
against released CMFs diagnostically; differences may reflect intentional gyro errors.
Forward-rendering disagreement with the sharp/blur pair is diagnostic because moving
objects, saturation, sensor noise and temporal quadrature violate the simple operator.
Do not call that disagreement ground-truth kernel error.

## Model-based comparison, after the physical-interface gate

Keep original RGB scoring as the published reproduction table. Initially compare our
existing grayscale IRCNN/DPIR priors in a separately labeled linear-luminance track:
Y=.2126R+.7152G+.0722B, without gamma. Also convert the original network's RGB output
to Y for this secondary comparison. No claim that grayscale priors reproduce an official
RGB IRCNN/DPIR benchmark. A later RGB-prior experiment requires its own frozen asset record.

Fixed settings: eight stages, sigma=.01, CG<=100, rtol=1e-5; frozen IRCNN, Protocol007's
shared multiplier 4, unchanged learned eight penalties, and existing DRUNet. These are
transferred settings, not tuned on this test set. Include identity and cyclic-next-ID
shuffled-motion controls, and a uniform-motion approximation using the image-center
trajectory at every pixel. Compare spatial/uniform with identical priors and schedules.
All spatial operations retain full image dimensions and global geometry.

Report full-support image metrics and a separate common-valid-mask comparison. Use the
intersection of every compared operator's support for fair masked scoring. Fix center
region to the central half-width and half-height (25% area); periphery is its complement.
Report both regions on their intersection with valid support; SSIM requires complete
7x7 valid windows. No data-dependent region selection or favorable image omissions.
Record per-stage convergence, failures, actual operator calls, runtime and memory.

First profile the lexicographically first case for memory/numerical feasibility without
altering these settings from its quality result. If full-resolution inference cannot
execute, record the failure; a tiled approximation needs a separately tested amendment.
Do not launch an impractical multi-day comparison before recording the measured cost.
Full comparisons require all 640 IDs; any smaller run is explicitly an engineering profile.
No confidence intervals or near-SOTA claim until independent scene/motion grouping is
established. Keep source hashes and case-level metrics for eventual grouped analysis.

References: authors' pinned repository and dataset README; CVPR2025 paper at
https://arxiv.org/html/2404.00916v3. The local real captures remain later transfer evidence.

## Acquisition-limited execution amendment — 13 September 2026

A resumed transfer produced 54 complete triples before Drive refused further downloads.
Freeze the exact complete-ID intersection and hashes before scoring these available cases.
Run the original network and CMF projectivity audit on this explicitly availability-selected
subset; do not substitute its mean for the complete benchmark or tune models on it.
Ignore macOS AppleDouble sidecars (`._*`) during inventory: they are filesystem metadata,
not extra benchmark samples. The expected full-split requirement remains 640 actual triples.

## Numerically diagnosed budget amendment — 13 September 2026

Protocol009's full-stage development gate passed all 12 cap300 restorations (96 solves),
whereas cap100 failed 6/12. Before inspecting any new image-quality results, permit a
new, separate ID000001 engineering profile with CG cap300 and unchanged rtol=1e-5,
eight stages, priors, parameters, masks and nine controls. Preserve cap100 outputs.
This tests full-resolution feasibility; no claim of benchmark-wide convergence follows.
Record process peak RSS and sampled MPS driver allocations, explicitly distinguishing
sampled allocation from true peak GPU memory. Do not tune settings from profile quality.
