# External paired video test

Protocol fixed on 26 November 2026 before scoring any GyroVD-Syn test reconstruction. The selected project models were fitted on GyroBlur-Synth. Earlier GyroVD work used a separate development panel from the authors’ training split.

## Population and endpoint

Evaluate the official GyroVD-Syn test list of 77 videos. Record all 100 captures in each sequence. The primary comparison follows the authors’ evaluator, frames 3–98 of each sequence (7,392 total). Summarize all 7,700 as a secondary endpoint. Analyze paired full-image RGB PSNR and SSIM, including the observed frame as a baseline. Primary incremental comparison is the frozen synthetic-profile hybrid with trees versus the official pretrained GyroBlur-Synth GDN. Also report the pre-tree ablation. Report percentile intervals by resampling complete videos. As a secondary analysis use the authors’ small, medium and large blur tertiles on the official scored frames. No test-specific adaptation or model selection.

## Model and data conventions

Each method sees only the current blurred image and its exposure gyro. The single-frame setup measures transfer to a video benchmark. Use the authors’ portrait rotation, exposure start and end timestamps, Android intrinsics and IMU axes. Integrate angular velocities as piecewise constant at their observed timestamps and project through the intrinsics (81 exposure samples). Both GDN and the compact initializer receive the field from nine equally spaced poses of that same exposure. Neither uses neighboring photographs, multi-frame flow or the sharp image. Apply the fixed gamma-2.2 wrapper from the prior GyroVD transfer protocol to the display-encoded inputs/outputs. Evaluate the published GDN and project checkpoints in distinct forward passes. The target remains the original 8-bit image after rotation. Compute frame RGB PSNR in unit-range display RGB and 7×7 uniform-window channel-mean SSIM, matching the documented evaluator. The adapter uses the pose integral over each actual gyro interval without extrapolating missing exposure coverage; a coverage error halts the run and requires investigation.

The test archive is `GyroVD_Syn_test.tar.gz` at dataset revision `874aec86a97efea6bfc4346af80ff799b1f23dbf`, SHA-256 `e6bb93cb4bbdb5557f20c5800e05ee3166e90a0110f6416759c99ac4ddf6dc0d`. See the [dataset](https://huggingface.co/datasets/rimchang/GyroDVD/tree/874aec86a97efea6bfc4346af80ff799b1f23dbf), [official evaluation code](https://github.com/rimchang/GyroDVD/blob/bdf3da525254adf52d11444cb2aef4980204c0fc/evaluation/eval_Syn/evaluate_GyroVD_Syn.py) and [camera conventions](https://github.com/rimchang/GyroDVD/blob/bdf3da525254adf52d11444cb2aef4980204c0fc/inference_GyroVDSyn.py).

Run from the release checkout with the benchmark dependencies installed. Save per-video CSVs on fast local storage and point the first argument at the extracted test directory.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python tools/gyrovd_test.py run "$GYROVD_TEST" "$OUT/gyrovd-test" \
  --gdn "$GDN_CHECKPOINT" --checkpoint "$MODEL_DIR/hybrid-selected.pt"
curl -fL -o "$OUT/gyrovd-test-blur.txt" https://raw.githubusercontent.com/rimchang/GyroDVD/bdf3da525254adf52d11444cb2aef4980204c0fc/datalist/statistics/GyroVD_Syn_test_blur_size.txt
.venv/bin/python tools/gyrovd_test.py summarize "$OUT/gyrovd-test" --blur-sizes "$OUT/gyrovd-test-blur.txt"
```

## Resuming on CUDA

On 26 November the existing MPS run was selected for migration to Colab. The transfer uses the same frozen models, native image resolution, exposure geometry, quantization and per-frame metrics. Before adopting CUDA scores, repeat the first completed Mac sequence, 0419/VID_20250419_163412, in a separate parity directory. Retain the original Mac rows in the scientific results. Check all 100 frame IDs and all four outputs with `tools/gyrovd_parity.py mac.csv cuda.csv`. For every restored output, require maximum absolute PSNR/SSIM drift within 0.02 dB / 0.0005 and absolute mean signed drift within 0.002 dB / 0.0001. Observed images are unchanged; allow only evaluator roundoff in their scores. Use float32 inference on both devices and disable CUDA TF32 and automatic mixed precision. The parity overlap contributes only once to the final results. Split production work at complete-video boundaries and preserve per-video device provenance.

On the Colab GPU runtime, use CUDA-enabled PyTorch and CuPy with a matching CUDA runtime. Put `hybrid-selected.pt`, `readout.npy` and `forest.npz` together in `$MODEL_DIR`. Set `$GDN_CHECKPOINT` to the official GDN checkpoint. The evaluator checks all four file hashes when it loads them. From the repository root, run the parity sequence and compare its CSV to the completed Mac copy.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
sequence=0419/VID_20250419_163412
python tools/gyrovd_test.py run "$GYROVD_TEST" "$OUT/cuda-parity" \
  --video "$sequence" --device cuda --gdn "$GDN_CHECKPOINT" \
  --checkpoint "$MODEL_DIR/hybrid-selected.pt"
python tools/gyrovd_parity.py "$MAC_SCORES/${sequence##*/}.csv" \
  "$OUT/cuda-parity/${sequence##*/}.csv"
```

After parity passes, copy the completed Mac CSVs into the production output directory on Colab. Run the same `run` command against that directory with `--device cuda` and omit `--video` to evaluate the outstanding test sequences. The runner validates existing rows, skips completed frames, and flushes scores after each new frame. Copy each completed CSV to persistent storage. Run `summarize` against the combined directory after all 77 videos finish.
