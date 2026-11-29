# Benchmark evidence

The benchmark summaries cover the complete public test sets. Every CSV records a frame or scene identifier and method. Run `python tools/scorecard.py` from the repository root to recompute the means. Comparisons below are paired within the named dataset and split.

## GyroBlur-Synth

All 640 released full-recipe test observations, their measured fields and their sharp targets. Score native 1280 × 720 linear RGB after clipping and truncating to 8-bit. Average per-frame RGB PSNR and 7 × 7 SSIM. The compact initializer agrees with the released GDN control at reported precision. The selected model reaches **27.47395 dB / 0.78685** versus **27.27591 / 0.78020**. It wins 629/640 on PSNR and 556/640 on both metrics. This test set has been used in earlier development comparisons. [Per-frame scores](gyroblur-synth.csv)

Median native inference latency on an Apple M4 Pro was 469 ms for the original GDN and 571 ms for the hybrid including trees, measured on all 640 frames. [Paired per-frame timings](../reproduction/records/gyroblur-synth-latency.csv)

The deployed synthetic output omits display sharpening. Applying the real finish to the synthetic winner reduced mean PSNR by 0.164 dB. A synthetic-only smoothing fit added 0.00013 dB, below the precision used for model selection.

The [GyroDeblurNet audit](../reproduction/gdn-gyro-audit.md) reports full-test sensitivity to a common perturbed gyro input and locates reconstruction error in the released saturation-synthesis regions.

## GyroBlur-Real-S

The authors describe 100 S22 captures. Their downloadable scene list contains 99 folders, numbered 001–100 with 083 absent. The observed photograph and all four restoration outputs were scored on all 99. [Public release inventory](https://drive.google.com/embeddedfolderview?id=1l7TJ9qQCmLAY8FVV4t13x4rahcczw_Lz)

The same demosaicing, linear input and final display encoding apply to each arm. NIQE uses the MATLAB parameters (lower is better). TOPIQ-NR uses the KonIQ weights (higher is better). No sharp references are available. The published GDN baseline is 4.47 NIQE and 0.548 TOPIQ. Our common evaluator gives 4.5727 and 0.3238, so the paired differences apply to this conversion and scoring setup.

| Output on all 99 captures | TOPIQ ↑ | NIQE ↓ |
|---|---:|---:|
| Observed photograph | 0.1997 | 6.6186 |
| Pretrained GDN | 0.3238 | 4.5727 |
| Hybrid before display sharpening | 0.3188 | 4.5568 |
| GDN with the same gyro-directed finish | 0.3604 | 4.4285 |
| Selected gyro-directed hybrid | 0.3560 | 4.2644 |

On all 99 scenes the hybrid with matched sharpening has higher TOPIQ on 22, lower NIQE on 87, and both on 17. The published method averages and paired wins can be regenerated from the stored per-scene rows. The full-release result includes 10 captures used to select the sharpening parameters and 20 used for development monitoring. Compared with its own unsharpened output the finished hybrid improves both metrics on 92/99, and compared with unfiltered GDN it improves both on 91/99. [Per-scene scores and use during development](gyroblur-real.csv)

## GyroVD

On the full official GyroVD-Syn test, the frozen synthetic pipeline gained 0.146 dB over source-trained GDN. The pre-tree ablation gained 0.229 dB. Scores cover 7,392 official frames across 77 test videos, with uncertainty estimated by resampling videos. [Protocol](../reproduction/gyrovd-test.md) · [Per-frame scores](gyrovd-test.csv) · [Paired results](../reproduction/records/gyrovd-test-summary.json)

See the [paper reproduction guide](../reproduction/README.md) for matched baselines, ablations, controlled inversion and figure generation.

## Fresh inference and scoring

Use the camera-specific input formats described in the [README](../README.md). Both commands load the model once and write one row per frame. Supply a new CSV filename for each run.

```bash
uv run --frozen --extra benchmark python tools/evaluate.py synthetic "$S_TEST" synthetic-run.csv \
  --checkpoint "$MODEL_DIR/hybrid-selected.pt"

uv run --frozen --extra benchmark python tools/evaluate.py real "$R_PREP" real-run.csv \
  --checkpoint "$MODEL_DIR/hybrid-selected.pt" --metric-weights "$HOME/.cache/torch/hub"
```

For real scoring the directory passed to `--metric-weights` must contain `checkpoints/cfanet_nr_koniq_res50-9a73138b.pth` and `pyiqa/niqe_matlab_params.mat`. Both use pyiqa 0.1.16 on CPU. The restoration runs on MPS.

The archived GimbalBlur check used one aligned JPEG pair per official test scene across three phones (43 pairs), dataset revision `d3130a159fcebe897847d5bc52451c8c10107f2f` and evaluator revision `9d794bcd6b6821d89e4b8d91c7e0a133d2442ead`. The historical GyroVD check used 100 frames from 20 training-split videos. The GyroVD runner computes PSNR and SSIM. Its archived LPIPS values come from the original A100 evaluation. [GimbalBlur records](gimbalblur.csv) · [GyroVD development records](gyrovd-syn.csv)

```bash
uv run --frozen python tools/gimbalblur.py "$GIMBALBLUR" gimbal-run.csv
uv run --frozen --extra benchmark python tools/gyrovd.py "$GYROVD_SYN_TRAIN" gyrovd-run.csv \
  --checkpoint "$GDN_WEIGHTS/gdn_synth_epoch300.pt"
```

## Paired results

The source-test distribution includes all 640 synthetic frames. The matched-sharpening scatter includes all 99 real photographs. Positive vertical changes indicate lower NIQE. [Full-release paired distributions](../paper/figures/paired-cvpr.pdf)

## Release verification

The release verification includes both the GyroBlur benchmarks and the archived development checks. Synthetic mean PSNR agreed with the research record to within 0.000001 dB. The independent real-camera inference path differed by 0.00000030 in mean TOPIQ and 0.0000503 in mean NIQE. GimbalBlur scores matched exactly. The GyroVD-Syn control was originally measured on an A100; rerunning on MPS gave a mean difference of −0.00029 dB. See the [complete counts and maximum per-frame differences](reproduction.json). To regenerate that JSON, place the four new CSVs under the names printed by `python tools/verify_runs.py --help` and pass their directory to that script.
