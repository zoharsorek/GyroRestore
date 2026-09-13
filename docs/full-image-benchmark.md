# Full-image benchmark: execution status

**Update, 14 September:** acquisition is complete for all 640 listed test triples.
The [completed validation stage](completed-validation-stage.md) records the full-split
original-network evaluation and geometry audit. The subset profiles below are historical.

Latest follow-up: [physical-input audit and shuffled control](physical-input-audit.md).

Latest continuation: [54-case baseline and independent solver diagnosis](solver-diagnosis.md).
The older measurements below are retained as historical evidence.

13 September 2026. The next validation target is the complete paired GyroBlur-Synth test
set. [Protocol 008](../protocols/008-full-image-benchmark.md) was committed as `c7a48cf`
before the new benchmark work. Center-crop execution is no longer the scientific test of
spatially varying blur. No new model training took place in this iteration.

## Acquisition and reproducibility

The official listing contains 640 blurred RGB images, 640 sharp references and 640
released CMFs. The raw test gyro and 640 starting indices are available; all proposed
11-sample slices pass bounds checks. The original 1920x1080 construction uses a (320,180)
crop origin to produce the complete 1280x720 benchmark image. Its translated principal
point is (640,360), not the center of a newly selected small patch.

The downloader saved and checksummed 498 assets before repeated public-download failures
from Google Drive. Bulk acquisition was paused. The complete matching-triple gate is
unsatisfied, so **no 640-image mean or published-baseline reproduction is reported**.
Files are retained on the SSD under `Zohar Research/benchmarks/GyroBlur-Synth` for resume.
The one already acquired official triple remains an engineering fixture, disclosed as
previously inspected. [Acquisition record](../reports/protocol008-acquisition.json).

The published evaluator now saves one atomic completion record per case, checks
source/manifest/checkpoint bindings on resume, and verifies retained predictions and
input hashes. An interrupted/resumed test verifies that completed inference is retained.
A new `--resume` flag exposes this behavior; no network architecture or scoring changed.

The updated original-network runner was exercised at full resolution on the same one
available triple and resumed without recomputation. RGB PSNR/SSIM remained
28.4731 dB / .802558. On the physical comparison's identical linear-luminance mask,
the original network scores 28.913 dB / .827609, versus spatial shared-scalar IRCNN's
22.762 dB / .439631. This substantial gap is a development finding from one image.
[Original-network record](../reports/protocol008-original-first-case.json).
The process RSS high-water mark was 606 MB; the post-resume MPS driver snapshot was
2.28 GB. Neither is a peak-GPU-memory measurement for the physical solver.

## Component 1: does the released field define a physical operator?

A new tested adapter reconstructs nine midpoint-referenced trajectories from the eight
CMF increments. It fits normalized projective maps on a fixed grid and validates every
released grid location. The rejection tolerance, fixed before execution, is .001 pixels.
On ID 000001, the maximum residual is about .00000188 pixels, so its field passes.

The clean raw-gyro reconstruction differs from the released field by about .956 pixels
per incremental vector on average (maximum 1.744). This is not a ground-truth kernel error:
the released input may include gyro perturbations, and exact perturbation/index
correspondence remains unresolved. Clean and released-field tracks must stay distinct.
The decoded field preserves the actual input supplied to the published network.

The authors describe a 640-case synthetic test set with gyro-derived blur, including
additional degradations and moving objects. Their reported GyroDeblurNet result is
27.28 dB / .7803 SSIM. Those statements describe the published experiment, not results
reproduced here. [Paper](https://arxiv.org/html/2404.00916v3),
[authors' data instructions](https://github.com/hmyang0727/GyroDeblurNet).

## Component 2: first full-image engineering profile

ID 000001 is evaluated at its full 720x1280 dimensions on native MPS. The original
pretrained grayscale IRCNN/DRUNet priors use linear luminance (.2126R+.7152G+.0722B).
This secondary track is not an official RGB IRCNN/DPIR benchmark. It retains eight stages,
sigma .01, CG<=100 and rtol=1e-5. The shared multiplier 4 and learned parameters are
transferred unchanged from Protocol 007, without tuning on this image.

All compared operators use the same support intersection (90.11% of the full image).
The center is the central half-width/half-height; periphery is its complement. SSIM
uses only complete valid seven-pixel windows. Full-support scores are retained separately.

The initial controls show numerical failures in the first data solve for fixed IRCNN
and learned IRCNN. DPIR also fails the required all-stage convergence check. These runs
are retained with blurred-input fallback scores, not presented as completed restorations.
Shared-scalar IRCNN converges with both spatial and uniform motion. The uniform model
uses the image-center trajectory everywhere, preserving the prior and schedule.

| Shared-scalar IRCNN | Full valid PSNR | Center PSNR | Periphery PSNR | Full valid SSIM |
|---|---:|---:|---:|---:|
| Spatial motion | 22.762 dB | 21.676 dB | 23.264 dB | .439631 |
| Uniform center trajectory | 21.944 dB | 21.415 dB | 22.166 dB | .442439 |

The spatial model gains .818 dB overall and 1.098 dB at the periphery, versus .262 dB
at the center. Overall SSIM is slightly lower. The blurred input has .543 SSIM on common
support, so this is not an across-metric restoration success. One previously seen case
cannot establish superiority, generalization, novelty or near-SOTA quality.

[Case-level profile](../reports/protocol008-full-image-profile.json) retains every method,
convergence failure, region, operator-call count and time. Timings are engineering
measurements on a shared Mac, not controlled latency benchmarks. Peak memory is not
measured in this first profile; that gate remains pending before a larger physical sweep.

## Resume the work

First obtain the complete official test folders from the authors or supply an existing
local copy. Then run:

```bash
uv run --frozen gyrorestore prepare-gyroblur --root /path/to/GyroBlur-Synth/test \
  --output full-test-manifest.json
uv run --frozen gyrorestore gyrodeblur --manifest full-test-manifest.json \
  --checkpoint /path/to/ckpt_gyroblur_synth_epoch_300.pt \
  --device mps --output runs/gyroblur-full
# If interrupted, use the same manifest, source and output:
uv run --frozen gyrorestore gyrodeblur --manifest full-test-manifest.json \
  --checkpoint /path/to/ckpt_gyroblur_synth_epoch_300.pt \
  --device mps --output runs/gyroblur-full --resume
```

Compare the complete result to the existing .05 dB / .001 reproduction tolerances;
retain a mismatch rather than adjusting scoring. For physical-interface auditing, use
`cmf_operator.decode` on each released field and retain every rejected ID. The tested
`spatial_profile.run` API evaluates only the first manifest ID with spatial/uniform controls;
its name and report explicitly identify an engineering profile.

Before the complete model-based sweep, diagnose convergence and measure memory/compute
on suitable development cases. Any solver/preconditioning or budget change needs a dated
protocol amendment and independent numerical checks; preserve these failures. Freeze
full-split raw/released-gyro provenance and independent scene/motion groups before
statistical claims. Add the cyclic shuffled-field control when the next field is available.
Keep the real SSD recordings for subsequent transfer validation.

## Software verification

352 tests pass with 100% first-party statement/branch coverage, including published-weight
and MPS checks. Lint/format checks and source/wheel packaging tests pass. Each new
production module has a dedicated test and a code-map justification. The complete
benchmark, complete CMF audit, independent grouping and solver memory gates remain pending.
