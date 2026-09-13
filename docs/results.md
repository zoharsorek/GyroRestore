# Current results

The [completed validation stage](completed-validation-stage.md) is the current evidence:
all 640 original GyroDeblurNet test images reproduced at **27.2759 dB / 0.780203 SSIM**,
all 640 blur fields passing the geometry audit, a complete 64-case training intake pilot,
and controlled natural-image mismatch diagnostics. Those diagnostics are exploratory;
they do not establish independent validation or near-SOTA performance for our pipeline.

The older measurements below preserve the procedural parameter-learning stage. They are
not the latest benchmark result. Its [detailed report](ircnn-parameter-learning.md) records
the fixed protocols and the negative result against shared tuning and DPIR.

## Controlled paired pilot

Eight 32×32 procedural training draws, four validation draws and four held-out evaluation
draws; eight epochs with no post-evaluation budget increase. This is not public-data training.
All methods below use the same per-image common mask and four evaluation IDs.

| Method | Mean PSNR dB ↑ | Mean SSIM ↑ | Failures |
|---|---:|---:|---:|
| IRCNN fixed | 39.23 | 0.990755 | 0 |
| IRCNN learned penalties | 40.79 | 0.993983 | 0 |
| IRCNN shared scalar | 41.19 | 0.994621 | 0 |
| DPIR | 43.92 | 0.997184 | 0 |

Learned penalties improve on fixed IRCNN but do not beat shared tuning or DPIR.
The no-gyro and shuffled-gyro controls also lose to learned IRCNN on these four draws.
This is limited evidence of the gyro model's usefulness, not statistical superiority or
physical calibration. High scores on small procedural textures are not comparable to
public benchmark scores. [Exact per-case controls](../reports/protocol007-controls.json).

## Integration and deployment

| Check | Evidence | Scope |
|---|---|---|
| Original IRCNN versus CPU adapter | Exact denoiser match; tight FFT/HQS parity | Numerical fixtures |
| MPS execution and gradients | Passed declared CPU/MPS tolerances | Published-weight fixture and small learning pilot |
| Original RGB GyroDeblurNet | 28.4731 dB, SSIM .802558 | One official image; not the 640-image average |
| Fixed and learned IRCNN on SSD capture 120113 | Both smoke runs passed | One provisional 256×256 crop; no sharp reference |
| Test suite at pilot completion | 339 passed; 100% first-party statement/branch coverage | Software verification, not scientific validation |

## Still unestablished

The published GyroDeblurNet benchmark is now reproduced. Our new model-based pipeline
has not demonstrated near-SOTA performance, and real-camera calibration remains unvalidated. Public paired-data learning
and physical uncertainty experiments follow the [roadmap](roadmap.md).

The [report index](../reports/README.md) preserves numerical evidence and negative results.
Repository maintenance does not replace those experiment records with newly claimed metrics.
