# Single-gain backprojection control

Protocol fixed 28 November 2026, after the preceding benchmark results were available and before fitting the scalar or scoring this control. This is a post-hoc ablation of the source-trained hybrid.

Use the frozen compact GDN output (clamped to unit-range linear RGB) as the common initializer. Use the same measured 81-pose exposure, adjoint, support and saturation mask, wavelet noise estimate, clipping at twice that estimate and support normalization as the pre-tree hybrid. Denote the resulting three-channel backprojection by s. The scalar arm returns clip(x0 + alpha s, 0, 1). It uses one gain shared across all positions, channels, frames and datasets. The existing pre-tree arm applies its fitted band gains, chroma adjustment and linear RGB readout to the same evidence.

Use the 320 source training IDs in records/readout-split.json and both historical 256-by-256 readout crops per ID. Sample rows and columns 32, 36, ..., 220 in each crop (zero-based), the same grid as the source linear readout. Pool all 4,423,680 RGB channel samples equally. Fit alpha by least squares in linear RGB before output clipping or quantization, with the nonnegative closed-form solution max(0, sum(s * (target - x0)) / sum(s * s)). Accumulate both sums in float64. Require a positive denominator and finite inputs. If the fitted gain is zero, retain it. Freeze and record the fit before running either test. The earlier 16-crop smoothed-update pilot used different directions and is excluded from fitting.

Evaluate the initializer, scalar arm and frozen pre-tree arm on the same inputs in a single forward pass. Use the native 8-bit linear RGB benchmark convention on all 640 GyroBlur-Synth test frames. On GyroVD-Syn use the existing gamma wrapper, camera adapter and display-RGB scorer. Score the official 7,392 frames (3–98 of each of 77 videos) and all 7,700 frames for sensitivity. These are the two complete paired test sets. The S22 captures have no paired targets.

Report per-frame means of PSNR and SSIM. The two planned paired contrasts are scalar minus initializer and pre-tree minus scalar. Report higher-score frame counts, and percentile intervals from 10,000 resamples of entire gyro-window groups on GyroBlur-Synth or entire videos on GyroVD-Syn (NumPy default RNG seed 0). Preserve the frame-weighted mean under resampling. Validate replayed initializer and pre-tree means and per-frame scores against the original benchmark before interpreting the contrasts. Report both contrasts even if either change is zero or negative. Keep trained weights, preprocessing and gain fixed throughout both tests.

The [frozen gain record](records/scalar-gain.json) includes both pooled sufficient statistics and all 640 training-crop contributions. The fitted gain is 0.18882962590955546. The scalar gives each sampled channel value equal weight. The hybrid’s linear readout uses inverse crop-MSE weighting. Their test contrast therefore includes the fitting and weighting choices.

On all 640 GyroBlur-Synth test frames, the scalar gains 0.02470 dB over the initializer (95% gyro-window bootstrap interval 0.01526 to 0.03642). The pre-tree hybrid gains a further 0.07273 dB (0.04728 to 0.09412). The corresponding mean SSIM gains are 0.000829 and 0.003059. [Paired source scores](../benchmarks/scalar-gyroblur.csv)

On all 7,392 official GyroVD-Syn test frames, the scalar minus initializer contrast is +0.10835 dB (95% video-bootstrap interval +0.09797 to +0.11971) and +0.001900 SSIM (+0.001453 to +0.002406). Pre-tree minus scalar is +0.12040 dB (95% video-bootstrap interval +0.10012 to +0.14181) and +0.003594 SSIM (+0.002901 to +0.004317). The [paired external scores](../benchmarks/scalar-gyrovd.csv) also include frames 1, 2, 99 and 100 of every video for the all-frame sensitivity check. The [complete summary](records/scalar-summary.json) includes frame and group win counts, clustered intervals, baseline replay discrepancies and SHA-256 digests.

## Reproduction

Run from the release checkout with its benchmark dependencies, CUDA-enabled PyTorch, CuPy and zstd. Set `S_DATA` to the GyroBlur-Synth root, `PAIR_DATA` to the archived source training pairs with their retimed poses, and `V_DATA` to the extracted GyroVD-Syn test set. The selected model directory must include the assets documented in MODEL.md. Keep the generated shards and fit outside the checkout. To evaluate with the released gain, copy `reproduction/records/scalar-gain.json` to `$OUT/fit/gain.json` after creating the directories and skip both fit commands. This path requires only the two test datasets and frozen model assets. The archived source training pairs are needed only to refit the gain.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/shards" "$OUT/inputs" "$OUT/fit"
python tools/scalar_source_prepare.py fit "$S_DATA" "$OUT/shards" --pairs "$PAIR_DATA"
python tools/scalar_source_prepare.py test "$S_DATA" "$OUT/shards"
for shard in "$OUT"/shards/*.tar.zst; do tar --zstd -xf "$shard" -C "$OUT/inputs"; done
python tools/scalar_source.py fit "$OUT/inputs" "$OUT/fit/gain.json" --checkpoint "$MODEL_DIR/hybrid-selected.pt"
python tools/scalar_source.py test "$OUT/inputs" "$OUT/source" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --gain "$OUT/fit/gain.json" --save-frame 117 384 505
python tools/scalar_gyrovd.py run "$V_DATA" "$OUT/video" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --fit "$OUT/fit/gain.json"
awk 'FNR == 1 && NR != 1 {next} {print}' "$OUT"/video/VID_*.csv > "$OUT/scalar-gyrovd.csv"
python tools/scalar_statistics.py "$OUT/fit/gain.json" "$OUT/source/scores.csv" "$OUT/scalar-gyrovd.csv" > "$OUT/scalar-summary.json"
python tools/scalar_figure.py "$S_DATA/test" "$OUT/source/visuals" "$OUT/scalar-examples.png"
```

To regenerate the six registered images in the hybrid method diagram, run the following on the same prepared source data. The extractor replays frame 117 on CUDA, selects the crop from the observed photograph and verifies the two endpoint images against the scalar run. The renderer uses one display gamma for image intensities, and maps zero to neutral gray in the signed RGB residual and update.

```sh
python tools/method_trace.py "$OUT/inputs" "$OUT/method-trace" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --visuals "$OUT/source/visuals"
python tools/method_figure.py "$OUT/method-trace/frame-000117.npz" paper/figures/method
```
