# Full-test trajectory intervention

Protocol fixed before scoring on 26 November 2026. GyroBlur-Synth has 640 official full-recipe test observations. This panel was previously used in method development. Every frame is evaluated at native resolution in linear RGB, with output byte truncation, full-image RGB PSNR and 7×7 SSIM. The compact initializer receives the correct released field in every arm and runs once per frame. No parameters are refitted.

The primary mechanistic contrast is the selected correction with the correct trajectory versus the same correction using an unrelated trajectory. Both the discrepancy backprojection and the final trees use the assigned operator. For each eligible donor (a frame in a different nonoverlapping gyro-window group), compare the log ratio of the paths' mean projected lengths. Length sums the 80 successive 2D displacements at each of 17×11 regular field-of-view points, then averages over the grid. Choose the closest length, breaking ties by lowest numeric frame ID. Donors can be reused. This pairs blur magnitude and breaks the correspondence with the current frame. All inputs to the assignment come from released fields and gyro groups. Distinct gyro groups do not guarantee distinct visual scenes.

Secondary comparisons include the initializer alone, image-feature trees on the initializer, the measured pre-tree hybrid, and image-feature trees on that same pre-tree hybrid. Both image-feature fits use the same training cases, supervised budget and boosting settings as the exposure-feature readout, and use their own matched targets. Additional frozen interventions multiply each of the 81 measured rotations' rotation vectors relative to the exposure center by 0, 0.5 or 1.5 and rebuild the homographies. The 0× case runs the correction with an identity blur operator; the initializer-alone arm disables the entire correction. These perturbations affect only the correction branch. They probe sensitivity downstream of the frozen initializer under nominal-trajectory training. During historical fitting, the exposure-feature matrix used the official GDN forward and the image-feature matrix used its compact reduction. The two readouts applied to the pre-tree estimate share target images, sampling, weights, boosting budget and inference initializer.

Report paired PSNR and SSIM differences for all cases, number of frame wins, and a frame-weighted 95% percentile interval from 10,000 bootstrap resamples of the 13 gyro-index groups (seed 0). These intervals describe variation among the available groups; they do not account for development reuse, donor dependence or multiple secondary contrasts. Synthetic benchmarks do not provide a new acquisition domain.

## Reproduction

Use the environment and external datasets and checkpoints from the [paper reproduction guide](README.md). The external project model directory contains the `trajectory-controls/` subdirectory with both packed forests and source LightGBM models. Their SHA-256 digests are in [trajectory-models.sha256](trajectory-models.sha256). The optional packer reads the original model text with LightGBM and rounds thresholds down to represent split predicates on float32 features.

```bash
control="$OUT/trajectory"
controls="$MODEL_DIR/trajectory-controls"
manifest="$PWD/reproduction/trajectory-models.sha256"
(cd "$controls" && shasum -a 256 -c "$manifest")
.venv/bin/python tools/trajectory_control.py prepare "$S_TEST" "$control"
.venv/bin/python tools/trajectory_control.py run "$S_TEST" "$control" \
  --checkpoint "$MODEL_DIR/hybrid-selected.pt" --controls "$controls"
.venv/bin/python tools/trajectory_statistics.py "$control/scores.csv" "$control/donors.csv"
```

To repack the external control models, run `uv run --script tools/pack_control_trees.py "$controls" "$controls"`. For a concurrent full-field E1 comparator pass, add `--gdn "$GDN_CHECKPOINT" --e1-crops "$OUT/e1-official-crops"` when starting a fresh run. These optional float32 linear crops hold the official GDN prediction before clipping or quantization on the central 192×192 scoring region.

### Equal-length donor sensitivity

After constructing the input-only donor manifest, its 95th-percentile absolute length mismatch was 27.8%. We added a sensitivity arm before inspecting aggregate scores, after checking the first frame's outputs. It uses the same assigned donor, rescales its rotation vectors about the optical center, and numerically matches its mean projected path length to the recipient's (relative tolerance 0.00001). The primary nearest-donor arm and all frames are retained.
