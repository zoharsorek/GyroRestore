# GyroRestore

Single-image deblurring from a linear RGB observation and measured camera motion. Two inference profiles share a compact GyroDeblurNet initializer and a spatially varying blur operator. The profile selects the output appropriate for the camera and evaluation objective.

| Dataset and scope | Selected output | Selection evidence |
|---|---|---|
| GyroBlur-Synth · 640 official full-recipe test frames | Hybrid + three frozen RGB LightGBM models | 27.4740 dB / 0.78685 SSIM. Higher PSNR than pretrained GDN on 629/640 frames (+0.1980 dB mean). |
| GyroBlur-Real-S · all 99 released scenes | Hybrid + two gyro-directed luminance sharpening steps | TOPIQ 0.3560 / NIQE 4.2646. Both improve over the pre-finish hybrid on 91/99 scenes, including 63/69 in the held-out split. |
| GimbalBlur · one paired JPEG per official test scene, 43 scenes | Retain the observed photograph | 21.3933 dB / 0.63077 SSIM. The strongest tested hybrid by PSNR reached 19.3059 dB / 0.56569. |
| GyroVD-Syn · 100 frames, 20 unseen training-split videos | Published GDN baseline on the historical comparison | 28.6791 dB / 0.78380 SSIM. Transfer of the current hybrid remains unmeasured on this panel. |

[Read the paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex)

The packaged inference commands implement the two GyroBlur profiles. [Benchmark protocols, controls and per-frame evidence](benchmarks/README.md).

## How restoration works

The initializer produces a first sharp estimate. The camera model simulates its exposure and compares the prediction with the observation. The hybrid backprojects a bounded discrepancy through the gyro trajectory, retains chroma and applies a fitted linear RGB correction.

- **Synthetic** uses the released motion field to recover the calibrated 81-pose exposure. Three 96-tree models predict the final bounded RGB residual. Output is linear 8-bit RGB in the benchmark convention.
- **Real** uses synchronized S22 gyro samples for both the GDN field and the exposure operator. A local motion direction derived from the pose covariance guides two sharpening steps on display luminance. Output uses the benchmark's gamma-2.2 display encoding.

## Run one frame

The inference backend uses Apple silicon, Metal and PyTorch 2.10. From this checkout, install the locked environment with Python 3.12 and uv.

```bash
uv sync --frozen --python 3.12
uv run --frozen gyrorestore --help
```

Place the project checkpoint in `weights/hybrid-selected.pt` or supply its location with `--checkpoint`. The loader verifies SHA-256 before inference. The linear coefficients and packed LightGBM trees ship with the package. [Checkpoint provenance and local setup](MODEL.md).

```bash
uv run --frozen gyrorestore --checkpoint weights/hybrid-selected.pt synthetic \
  "$S_TEST/avg_blur/000384.png" "$S_TEST/camera_motion_field/000384.npy" restored-s.png

uv run --frozen gyrorestore --checkpoint weights/hybrid-selected.pt real \
  "$R_PREP/002.png" "$R_PREP/002.json" restored-r.png
```

Set `S_TEST` to the official GyroBlur-Synth test directory and `R_PREP` to the prepared real dataset directory. Synthetic input is 1280 × 720 linear RGB with a 640 × 360 × 16 float motion field (width × height × channels). Real input is 760 × 1000 linear RGB with 11 timestamps in nanoseconds and angular velocities in radians per second. To prepare the S22 captures from the authors' DNG release:

```bash
uv run --frozen --extra raw python tools/prepare_real.py "$R_RAW" "$R_PREP"
```

## Verify

```bash
uv run --frozen --extra dev pytest
uv run --frozen --extra dev ruff check .
uv run --frozen --extra dev ruff format --check .
python tools/scorecard.py
```

See the [benchmark reproduction commands](benchmarks/README.md) for fresh end-to-end scoring. The full research checkout and experimental history are on the local `main` branch. This release branch is `release/selected-pipelines`.

## Attribution

The initializer derives from GyroDeblurNet by Yang et al. (CVPR 2025). The vendored architecture is pinned and hash-checked. Original project code and upstream materials retain their respective terms. [Model and asset provenance](MODEL.md) · [License](LICENSE) · [Upstream notice](THIRD_PARTY_NOTICES/GyroDeblurNet.txt).
