# Gyro-Guided Residual Correction for Single-Image Deblurring

[Full paper (PDF)](paper/main.pdf) · [Short paper (PDF)](paper/main_short.pdf) · [LaTeX source](paper/main.tex) · [Reproduction guide](reproduction/README.md)

GyroRestore performs single-image deblurring from a linear RGB observation and measured camera motion. Two inference profiles share a compact GyroDeblurNet initializer and a spatially varying blur operator. The profile selects the output appropriate for the camera and evaluation objective.

| Dataset and scope | Selected output | Selection evidence |
|---|---|---|
| GyroBlur-Synth · 640 official full-recipe test frames | Hybrid core + three frozen RGB LightGBM models | 27.4740 dB / 0.78685 SSIM. Higher PSNR than pretrained GDN on 629/640 frames (+0.1980 dB mean). |
| GyroBlur-Real-S · all 99 released scenes | Hybrid core + two gyro-directed luminance sharpening steps | TOPIQ 0.3560 / NIQE 4.2644. With identical sharpening, GDN reaches 0.3604 / 4.4285. The hybrid improves NIQE on 87/99 scenes, TOPIQ on 22/99 and both on 17/99. |
| GyroVD-Syn · 7,392 official frames from all 77 test videos | Hybrid core + the same RGB trees | 27.773 dB / 0.75315 SSIM (+0.146 dB over pretrained GDN). The core alone gains 0.229 dB. |

## Experiment guide

| Paper experiment | Reproduction instructions |
|---|---|
| Eight-stage inversion on matched and full-recipe observations | [Controlled inversion on 640 crops](reproduction/README.md#controlled-inversion) |
| Frozen hybrid on synthetic frames and real photographs | [Full-frame inference, scores and figures](reproduction/README.md#main-comparisons-and-figures) |
| Inference time on one T4, all 640 GyroBlur-Synth test frames | [Reproduce the three-way timing](reproduction/README.md#three-way-timing-on-one-t4) · [Per-frame measurements](reproduction/records/t4-fast-three-way.csv) |
| Transfer to a second camera dataset | [GyroVD-Syn official video test](reproduction/gyrovd-test.md) |
| Ablations and diagnostic controls | [Core controls and equal-crop inversion](reproduction/README.md#isolating-the-core-and-matching-the-inversion-inputs), [trajectory swaps](reproduction/trajectory-control.md), [single fitted gain](reproduction/scalar-control.md), [gyro perturbations](reproduction/gdn-gyro-audit.md), [real exposure timing](reproduction/real-shutter.md) |

The [benchmark records](benchmarks/README.md) contain the per-frame evidence used in the paper.

## Public datasets

| Dataset | Split used in the paper | Official download |
|---|---|---|
| GyroBlur-Synth | Source fitting uses the training split. Evaluation uses all 640 full-recipe test frames. | [GyroDeblurNet authors’ release](https://drive.google.com/drive/folders/1Bv-A2biucSXWS8EwwoLVzREDcwoDrjzi) |
| GyroBlur-Real-S | All 99 released Samsung Galaxy S22 scenes, with raw observations and synchronized gyro measurements. | [GyroDeblurNet authors’ release](https://drive.google.com/drive/folders/1l7TJ9qQCmLAY8FVV4t13x4rahcczw_Lz) |
| GyroVD-Syn | Official synthetic test split, frames 3–98 of each of 77 videos (7,392 scored frames). | [GyroVD_Syn_test.tar.gz on Hugging Face](https://huggingface.co/datasets/rimchang/GyroDVD/blob/874aec86a97efea6bfc4346af80ff799b1f23dbf/GyroVD_Syn_test.tar.gz) |

## Reproduce the main results

From a fresh checkout, run the following with Python 3 to recompute the complete-test means from the published per-frame scores. This takes no model downloads or GPU.

```bash
git clone https://github.com/zoharsorek/GyroRestore.git
cd GyroRestore
python3 tools/scorecard.py
```

Fresh reconstruction uses the public datasets above and the frozen model bundle. The selected hybrid weights and two fitted readouts are available by [request to the maintainers](https://github.com/zoharsorek/GyroRestore/issues/new). See [model access and checksums](MODEL.md).

## How restoration works

The initializer produces a first sharp estimate. The camera model simulates its exposure and compares the prediction with the observation. The hybrid backprojects a bounded discrepancy through the gyro trajectory. The hybrid core uses 48 frequency-band gains and 21 linear color coefficients. Both profiles use the released backbone weights.

- **Synthetic** uses the released motion field to recover the calibrated 81-pose exposure. Three 96-tree models predict the final bounded RGB residual. Output is linear 8-bit RGB in the benchmark convention.
- **Real** uses synchronized S22 gyro samples for both the GDN field and the exposure operator. A local motion direction derived from the pose covariance guides two sharpening steps on display luminance. Output uses the benchmark's gamma-2.2 display encoding.

## Run one frame

The synthetic command selects the CUDA field decoder and the Metal backend on Apple silicon. On NVIDIA machines, install a CUDA-enabled PyTorch build and CuPy matching the CUDA runtime. The real-image command uses Metal. From this checkout, install the locked environment with Python 3.12 and uv.

```bash
uv sync --frozen --python 3.12
uv run --frozen gyrorestore --help
```

Set `MODEL_DIR` to the external directory containing the three released model files. The loader verifies each file before use. [Checkpoint provenance and setup](MODEL.md).

```bash
uv run --frozen gyrorestore --checkpoint "$MODEL_DIR/hybrid-selected.pt" synthetic \
  "$S_TEST/avg_blur/000384.png" "$S_TEST/camera_motion_field/000384.npy" restored-s.png

uv run --frozen gyrorestore --checkpoint "$MODEL_DIR/hybrid-selected.pt" real \
  "$R_PREP/002.png" "$R_PREP/002.json" restored-r.png
```

For the synthetic core without the optional RGB trees, append `--core-only` to the synthetic command. Set `S_TEST` to the official GyroBlur-Synth test directory and `R_PREP` to the prepared real dataset directory. Synthetic input is 1280 × 720 linear RGB with a 640 × 360 × 16 float motion field (width × height × channels). Real input is 760 × 1000 linear RGB with 11 timestamps in nanoseconds and angular velocities in radians per second. To prepare the S22 captures from the authors' DNG release:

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

See the [benchmark reproduction commands](benchmarks/README.md) for fresh end-to-end scoring.

## Attribution

The initializer derives from GyroDeblurNet by Yang et al. (CVPR 2025). The vendored architecture is pinned and hash-checked. Original project code and upstream materials retain their respective terms. [Model and asset provenance](MODEL.md) · [License](LICENSE) · [Upstream notice](THIRD_PARTY_NOTICES/GyroDeblurNet.txt).
