# Spatial scales of the synthetic error

Protocol specified before examining scale-specific outcomes. This secondary analysis asks where in spatial frequency the previously reported PSNR gain occurs. It evaluates all 640 released GyroBlur-Synth test frames, with the original pretrained GDN and the frozen selected synthetic output, native linear RGB, 8-bit truncation, and identical targets. There is no refit or new subset.

For each output, form its signed RGB error with respect to the sharp reference. Let P(s) replace non-overlapping s×s blocks of that error with their channel means; block origins align with the top left. For s = 1, 2, 4, 8, 16, compute E(s), the average squared value of P(s). Report E(1)−E(2), E(2)−E(4), E(4)−E(8), E(8)−E(16), and E(16). These orthogonal components sum to the native MSE on each frame. They measure error at dyadic block scales. They are neither a ringing detector nor an image preference metric.

Report the paired change in linear RGB squared error for each component, its share of the pooled MSE reduction, and its direction across the 13 gyro groups. This decomposition weights pixels equally. The previous main endpoint averages per-frame PSNR and therefore weights frames differently. Validate each frame's summed energy against the original PSNR rows before summarizing. Confidence intervals reuse the gyro-window resampling protocol and are descriptive.

```bash
.venv/bin/python tools/spatial_error.py run "$S_TEST" "$OUT/spatial" "$MODEL_DIR/hybrid-selected.pt" "$GDN_CHECKPOINT"
.venv/bin/python tools/spatial_error.py collect "$OUT/spatial" "$OUT/spatial-error.csv"
```
