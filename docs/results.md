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

## Structured observation uncertainty — re-tested and not supported

[Protocol 014](../protocols/014-uncertainty-comparison-respecification.md) re-ran the
`none` / `diagonal` / `structured` comparison after three measurements showed Protocol 001's
configuration could not test it: its residual was near-white (87% injected noise), the
diagonal and structured arms carried identical total variance, and the divergence was an
unexplained optimisation effect rather than a wiring defect. The re-specification raised the
correlated share of observation error until the rank-7 mode subspace covered 97.2% of it.

| Arm | Mean PSNR dB ↑ | Final training MSE |
|---|---:|---:|
| diagonal | 46.9271 | 2.95e-05 |
| none | 46.5473 | 3.10e-05 |
| structured | 44.6927 | 4.12e-05 |

Structured loses to the matched diagonal control by **2.234 dB**, two-sided 95% interval
[−2.850, −1.618], failing both the +0.30 dB superiority margin and the −0.20 dB
noninferiority condition frozen in advance. The deficit narrowed from Protocol 001's
5.043 dB and the training gap from 2.65× to 1.39×, so the re-specification helped without
closing anything. Protocol 014 committed beforehand that a loss in this regime is stronger
evidence against the mechanism than the original, because the error lies almost entirely
inside the space the method can represent.

The result is robust to its own variance. Median −2.590 against a mean of −2.234, skew
+0.16, excess kurtosis −0.56, a 5% trimmed mean of −2.314, no case below −20 dB, and a
distribution-free Wilcoxon test at p = 3.7e−11. The large standard deviation is genuine
case-to-case spread — a wide, overlapping distribution with a consistent negative shift, in
which structured still wins 156 of 400 individual cases — rather than a tail of catastrophic
ones.

Two limits on reading it. The frozen power analysis was wrong, and not only because its
paired standard deviation of 1.010 dB came from four examples. That figure was measured at
`noise_std=0.01` and applied to a run at 0.0005, so it was transferred across precisely the
configuration change the protocol existed to make; the measured value at the new
configuration is 6.267 dB. A perfectly estimated standard deviation at the old setting would
still not have transferred. The achieved half-width was 0.616 dB rather than 0.099, which
does not change the verdict — more samples tighten the interval around −2.234 rather than
move it — but the sizing was not sound. And the optimisation divergence first seen at
Protocol 001 is narrowed, not explained; no mechanism is claimed. [Full record](../reports/protocol014-uncertainty-comparison.json).

## Still unestablished

The published GyroDeblurNet benchmark is now reproduced. Our new model-based pipeline
has not demonstrated near-SOTA performance, and real-camera calibration remains unvalidated.
Public paired-data learning follows the [roadmap](roadmap.md).

The [report index](../reports/README.md) preserves numerical evidence and negative results.
Repository maintenance does not replace those experiment records with newly claimed metrics.
