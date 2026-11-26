# Benchmark evidence

Every CSV records a frame or scene identifier and method. Run `python tools/scorecard.py` from the repository root to recompute the means. Comparisons below are paired within the named dataset and split.

## GyroBlur-Synth

All 640 released full-recipe test observations, their measured fields and their sharp targets. Score native 1280 × 720 linear RGB after clipping and truncating to 8-bit. Average per-frame RGB PSNR and 7 × 7 SSIM. The compact initializer agrees with the released GDN control at reported precision. The selected model reaches **27.47395 dB / 0.78685** versus **27.27591 / 0.78020**. It wins 629/640 on PSNR and 556/640 on both metrics. This test set has been used in earlier development comparisons. [Per-frame scores](gyroblur-synth.csv)

The deployed synthetic output omits display sharpening. Applying the real finish to the synthetic winner reduced mean PSNR by 0.164 dB. A synthetic-only smoothing fit added 0.00013 dB, below the precision used for model selection.

## GyroBlur-Real-S

All 99 released S22 captures, numbered 001–100 with 083 absent. The same demosaicing, linear input and final display encoding apply to each arm. NIQE uses the MATLAB parameters (lower is better). TOPIQ-NR uses the KonIQ weights (higher is better). No sharp references are available. This is an internal paired comparison; the project's TOPIQ implementation produced different absolute scores from the GDN paper.

| Subset | Output | TOPIQ ↑ | NIQE ↓ |
|---|---|---:|---:|
| All 99 | Pretrained GDN | 0.3238 | 4.5731 |
| All 99 | Hybrid before display sharpening | 0.3188 | 4.5559 |
| All 99 | Selected gyro-directed hybrid | 0.3560 | 4.2646 |
| Held-out 69 | GDN with the same gyro-directed finish | 0.3603 | 4.4312 |
| Held-out 69 | Selected gyro-directed hybrid | 0.3555 | 4.2551 |

The default maximizes the frequency of improving both no-reference metrics relative to the base hybrid. It does so on 91/99 scenes. Against unfiltered pretrained GDN it improves both metrics on 92/99. On the 69 held-out scenes with matched sharpening on both methods, the hybrid has lower mean NIQE and GDN has higher mean TOPIQ. The alternative case-384 color finish achieved higher mean TOPIQ (0.3654), higher NIQE (4.4074) and 73/99 joint wins. The 69-scene split was excluded from fitting the finish; its unfiltered outputs had been evaluated previously. Matched filtered GDN scores are available for the 20 monitor and 69 held-out scenes. [Per-scene scores and split membership](gyroblur-real.csv)

## GimbalBlur

One aligned JPEG pair per official test scene, 43 scenes distributed across three phones. Compare the observed JPEG, official GDN, the pre-tree hybrid and the synthetic tree variant after dataset-specific gyro calibration. Mean PSNR / SSIM was **21.3933 / 0.63077** for the observed photograph, **19.1124 / 0.53262** for GDN, **19.3059 / 0.56569** for the pre-tree hybrid and **19.2076 / 0.56679** with the trees. For this protocol, retain the observed JPEG. The evidence supports an improvement over GDN from the pre-tree hybrid and a loss against the original photograph. The 43 selected frames represent the test scenes; the full multi-capture test set is larger. Dataset revision `d3130a159fcebe897847d5bc52451c8c10107f2f`, evaluator revision `9d794bcd6b6821d89e4b8d91c7e0a133d2442ead`. [Sample paths and scores](gimbalblur.csv)

## GyroVD

GyroVD-Syn was evaluated on 100 frames from 20 previously unseen **training-split videos**. Zero-shot published GDN led the common historical comparison at **28.6791 dB / 0.78380 SSIM / 0.3723 LPIPS**, ahead of the observed input (27.8532 / 0.76461 / 0.3762) and legacy DPIR. The later floor-adjusted DPIR reached 28.052 dB / 0.7490. These are historical controls. The selected S/R hybrid has no measured result on this 100-frame protocol. The research checkout contains the exact evaluator at `examples/v1_like_for_like.py` and the floor-adjusted run in `reports/v1-lfl-floor3/`. The GyroVD-Real archive is available locally; a completed selected-pipeline benchmark was not located. [GyroVD-Syn frame and video identifiers](gyrovd-syn.csv)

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

The two external controls can also be re-scored from local copies of the public datasets. GimbalBlur reads the observed and reference paths recorded in its CSV. GyroVD reads its recorded video and frame IDs, builds the camera field and runs the hash-verified published checkpoint. The GyroVD runner writes PSNR and SSIM; the recorded LPIPS scores are from the original A100 evaluation.

```bash
uv run --frozen python tools/gimbalblur.py "$GIMBALBLUR" gimbal-run.csv
uv run --frozen --extra benchmark python tools/gyrovd.py "$GYROVD_SYN_TRAIN" gyrovd-run.csv \
  --checkpoint "$GDN_WEIGHTS/gdn_synth_epoch300.pt"
```

## Paired results

Each distribution compares methods on identical frames. The upper-right plot uses a positive vertical value for a decrease in NIQE, so improvements on both real-image metrics appear in its upper-right quadrant.

![Paired results for GyroBlur-Synth, GyroBlur-Real-S, GimbalBlur and GyroVD-Syn](paired-results.png)

## Release verification

The release runners re-scored all four panels locally on 26 November 2026. Synthetic mean PSNR agreed with the research record to within 0.000001 dB. Real mean TOPIQ differed by 0.00000026 and mean NIQE by 0.000033. GimbalBlur scores matched exactly. The GyroVD-Syn control was originally measured on an A100; rerunning on MPS gave a mean difference of −0.00029 dB. See the [complete counts and maximum per-frame differences](reproduction.json). To regenerate that JSON, place the four new CSVs under the names printed by `python tools/verify_runs.py --help` and pass their directory to that script.
