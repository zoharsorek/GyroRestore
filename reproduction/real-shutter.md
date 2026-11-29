# Real-camera shutter-window control

The published Galaxy S22 convention pairs the capture with its nearest gyro timestamp and ten subsequent intervals. Across the 99 released photographs these samples span 47.56–48.52 ms while metadata specify 50 ms. We fixed this full-release diagnostic after observing the existing quality-score trade-off, before computing the new outputs. It tests whether that convention accounts for the trade-off. All weights, image handling, sharpening and metrics stay fixed.

The control linearly interpolates the recorded gyro onto eleven equally spaced times from the image timestamp to that timestamp plus the recorded exposure duration. We use the timestamp as first-row exposure start, assume the camera and gyro share a clock, and use a single spatially varying rotational exposure for the frame. No time offset, row readout, gain or cutoff is fitted. GDN and the hybrid receive the same sampled motion. The new field is built for both GDN's network and the hybrid operator; the same operator determines sharpening for both outputs. [Android timestamp convention](https://developer.android.com/reference/android/hardware/camera2/CaptureResult#SENSOR_TIMESTAMP)

Compare the core with GDN before and after identical sharpening on all 99. A joint win requires lower mean NIQE and higher mean TOPIQ compared to GDN with the same temporal convention. As a separate diagnostic, before sharpening compare the initializer and core under their common measured operator using the mean Huber penalty on valid unsaturated RGB values, with the model's threshold of twice its observed noise estimate. Reduced reblur error tests agreement with the assumed camera model. Real sharp targets are unavailable.

```bash
.venv/bin/python tools/real_shutter.py "$R_RAW" "$R_PREP" "$OUT/shutter" \
  --gdn "$GDN_CHECKPOINT" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --metric-weights "$UPSTREAM"
```

## Full-release results

| Motion convention | Matched sharpening | Hybrid − GDN TOPIQ | Hybrid − GDN NIQE | Frames favoring hybrid on both |
|---|---|---:|---:|---:|
| Published sample window | Before | -0.00507 | -0.01597 | 8/99 |
| Published sample window | After | -0.00441 | -0.16408 | 17/99 |
| Metadata shutter window | Before | -0.00527 | -0.01386 | 8/99 |
| Metadata shutter window | After | -0.00452 | -0.15420 | 15/99 |

On the published sample window, the median per-scene reduction in the masked Huber reblur loss is 6.23% before sharpening. The core reduces this loss in 99/99 scenes; 83 of those scenes have lower TOPIQ. With metadata-aligned samples the reduction is 5.52% and occurs in 99/99. Each loss is evaluated in linear light against the same input image, mask and operator for the two predictions within that condition.

The change in shutter boundaries preserves the quality-score trade-off. This outcome weakens a simple explanation in terms of the 47.6 ms window alone. It leaves synchronization error, row-dependent exposure and independent scene motion unmeasured.

[Per-scene scores and reblur losses](../benchmarks/gyroblur-real-shutter.csv) · [Full-set summary](records/gdn-real-shutter.json)

The paper figure is reproduced by passing `--shutter-scores "$OUT/shutter/scores.csv"` to `tools/gdn_gyro_figure.py "$OUT/shared-gyro"`. [Per-photo plot](../paper/figures/real-reblur.pdf)
