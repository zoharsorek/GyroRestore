# IRCNN integration and first parameter-learning result

13 September 2026. **Implemented and trained on native Apple MPS.** Component 2 now
has a conference-published starting method: [IRCNN, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhang_Learning_Deep_CNN_CVPR_2017_paper.html).
The authors' denoisers stay frozen; only eight bounded HQS penalty multipliers were
trained. This is a completed procedural feasibility pilot, not public-dataset training,
a reproduction of the paper's full benchmark, or evidence of novelty/near-SOTA.

## Architecture and what changed

```mermaid
flowchart LR
    G[Gyro, intrinsics, exposure] --> C[Original GyroDeblurNet motion generator]
    C --> A[Spatial blur operator A and exact adjoint]
    A --> S[HQS physical data solve]
    Y[Blurred grayscale image] --> S
    P[Eight learned scalar penalties] --> S
    S --> D[Original frozen IRCNN denoiser]
    D -->|Repeat eight stages| S
    D --> O[Restored image, mask, diagnostics]
    T[Sharp training target] --> L[Training loss]
    O --> L
    L -->|Update only penalties| P
```

Component 1 remains fixed. Component 2 uses the original seven-layer IRCNN classes and
released noise-specific weights from the authors' PyTorch implementation in DPIR commit
`15bca3fcc1f3cc51a1f99ccf027691e278c19354`. Source is preserved verbatim with hashes and
MIT notices. The bank checksum is
`a5fb2ea80cf97d84cd539a6c576033c8daaaaee4a9dbf3e6aa9b6c4fcaf68dcf`.

Our documented adaptations are the spatial masked CG solve, eight-stage schedule and
parameter-only learning. Each stage has its own frozen denoiser instance. Gradients
flow through the data solve and denoiser inputs, without updating CNN weights or changing
bank selection. We learn `rho_t = rho_base_t * exp(log(4) * tanh(theta_t))`; zero theta
reproduces the fixed schedule. Positive penalties alone do not prove PnP convergence.
DPIR/DRUNet remains an independently evaluated published comparison.

## Validation and the declared training budget

[Protocol 007](../protocols/007-ircnn-parameter-learning.md) was committed before
implementation and training (`4ff49f5`). The original denoiser matched exactly on CPU.
The eight-stage result matched the original circular-blur FFT solve to 9.45e-11 using
float64 and a tight reference tolerance. CPU/MPS outputs differed by 2.87e-6 and penalty
gradients by 6.52e-7, below the declared gates. Finite-difference, frozen-weight,
baseline-equivalence and exact CPU interruption/resume tests pass. MPS resume is supported
without promising bitwise device determinism. See [numerical record](../reports/protocol007-ircnn-parity.json).

The first baseline check stopped before any optimizer updates because CG's recursive
residual slightly underestimated its true residual. An independent regression test and
true-residual restart fixed termination, on both CPU and MPS. The 100-iteration cap,
1e-5 training tolerance, examples and optimizer budget were unchanged. This correction
and the original failed check are retained in Protocol 007.

Training used eight independent procedural sharp/blurred pairs at 32×32, four validation
pairs and four untouched evaluation pairs. The continuous-image renderer is independent
of the GyroDeblurNet reconstruction operator. The seeds, noise sigma .01, Adam learning
rate .03, eight epochs, batch size one and order were fixed in advance. Epoch 8 was
selected by validation MSE, with epoch zero eligible. The eight epoch loops, including
validation and frozen-weight checks, took about 186 seconds on this M4 Pro. MPS ran
without CPU fallback; all eight scalar gradients were finite and CNN weights remained
byte-identical. This small, smooth procedural distribution is deliberately limited.

Selected multipliers: `1.198, 2.450, 2.516, 2.392, 2.732, 2.939, 3.054, 3.165`.
The shared-scalar control selected 4 from the declared grid `[.25, .5, 1, 2, 4]` using
validation only. No budget was enlarged after seeing evaluation results.

## Held-out results and interpretation

All methods below use the same per-image intersection mask, four evaluation IDs, noise
setting, eight stages and maximum CG budget. MSE and PSNR score the valid linear grayscale
pixels without clipping; PSNR is averaged per image with range 1. SSIM uses range 1 and
only complete valid 7×7 windows. Equal stage limits do not mean equal actual compute.

| Method | Mean MSE ↓ | Mean PSNR dB ↑ | Mean SSIM ↑ | Failures |
|---|---:|---:|---:|---:|
| IRCNN fixed | 0.00012523 | 39.228 | 0.990755 | 0 |
| IRCNN shared scalar (4×) | 0.00007804 | 41.188 | 0.994621 | 0 |
| IRCNN eight learned penalties | 0.00008559 | 40.789 | 0.993983 | 0 |
| Learned IRCNN, no gyro | 0.00019864 | 37.759 | 0.987415 | 0 |
| Learned IRCNN, shuffled gyro | 0.00042342 | 36.039 | 0.983333 | 0 |
| DPIR / DRUNet | 0.00004190 | 43.921 | 0.997184 | 0 |

**DPIR wins this pilot.** Learned IRCNN improves over fixed IRCNN and its no-gyro/wrong-gyro
controls, but loses to the shared-scalar control. Separate per-stage parameters have not
shown added value over simple tuning. The correct-gyro comparison is encouraging for
these four draws; it does not establish statistical superiority or real-camera accuracy.
High scores on tiny procedural images are not comparable to published benchmark tables.

[Matched controls](../reports/protocol007-controls.json) retain every case, score,
iteration count, operator call count and failure. [Training record](../reports/protocol007-learning.json)
contains source hashes, per-step scalar gradients, epoch losses and validation selection.
Its earlier three-method evaluation uses each operator's own mask; use the common-mask
table above for cross-method comparisons. Recorded timings are diagnostics on a shared
Mac, not a controlled latency benchmark.

## Transfer to the SSD capture

Both fixed and learned IRCNN passed on frame 1's 256×256 center crop from
`capture_20251215_120113`: all eight data solves converged, inputs stayed unchanged,
and outputs were finite. Reblur RMSE was .003324 fixed and .003731 learned versus
.019251 for the input; the fixed run used 287 CG iterations, the learned run 222.
These numbers measure consistency with the assumed blur model, not sharp-image quality.

The raw 190 ms exposure, first-host clock anchors, nominal intrinsics, identity camera–IMU
rotation, zero bias and Mono16 normalization remain provisional. The learned multipliers
were transferred unchanged; the pre-existing real-smoke noise setting remains 2/255,
which selects a different fixed denoiser schedule from the .01 training pilot. This is
an explicit transfer setting, not in-distribution validation. No real image was a training
target or tuning input, and no PSNR/SSIM is fabricated without sharp ground truth.
Reports: [fixed](../reports/protocol007-real-fixed.json), [learned](../reports/protocol007-real-learned.json).

## Software verification

The final suite passed **339 tests**, including both available published-checkpoint
integrations and native MPS tests, with **100% first-party statement/branch coverage**.
Lint, formatting and source/wheel packaging checks passed. Every new production module
has a dedicated test and a justification in the code map. Verbatim vendor source is
excluded from coverage and checked by file hashes and behavior instead.
These software checks do not certify scientific validity.

## Reproduce

Install the locked development environment as in the README. Keep the published weight
bank outside Git; download `ircnn_gray.pth` from the authors' KAIR v1.0 release. The loader
checks its hash. In the following commands `uv` uses `.venv-research` through the exported
variable; output directories must not already exist.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-research
uv sync --frozen --extra dev
IRCNN_CHECKPOINT=/path/to/ircnn_gray.pth uv run pytest tests/test_ircnn.py -q
uv run gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --output runs/ircnn-pilot
# The same frozen experiment can pause and resume at an epoch boundary:
uv run gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --stop-after-epochs 4 --output runs/ircnn-first-half
uv run gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --resume runs/ircnn-first-half/checkpoint.pt --output runs/ircnn-resumed
uv run gyrorestore smoke-real --root /path/to/capture_20251215_120113 \
  --checkpoint /path/to/ircnn_gray.pth --method ircnn --device mps \
  --parameters runs/ircnn-pilot/selected.pt --output runs/ircnn-real-learned
```

Omit `--parameters` for the fixed real control. The calibrated `restore` command still
exposes the prior DPIR path; IRCNN is exposed through its tested Python interface and the
pilot/real-smoke commands above. Do not interpret the smoke path as a calibration bypass
for scientific evaluation. For post-selection controls, call
`gyrorestore.penalty_controls.run(selected, ircnn_checkpoint, dpir_checkpoint, output,
shared_multiplier=selected_value, device="mps")`, taking `selected_value` from the pilot
report. The output JSON retains all six methods and their common-mask case records.

## Remaining research decisions

1. Audit full public paired-data scene and motion groups, then freeze train/development/test
   manifests under Protocol 002. Do not train on the previously examined public test image.
2. Reproduce published full-benchmark baselines before drawing near-SOTA comparisons.
   Larger public-data training needs its own prospective budget and a fixed
   hyperparameter-selection protocol.
3. Retain IRCNN as the conference baseline, shared-scalar tuning as a mandatory control,
   and DPIR as the stronger observed comparator. Do not promote the learned schedule as best.
4. Test physically constrained gyro/calibration uncertainty or another proposal-driven
   modification only after defining its falsifiable metric and matched-compute controls.
   Scalar learning alone is existing prior art and has not established thesis novelty.
5. Validate real-camera timing, axes, intrinsics and radiometry before physical accuracy
   claims. Unpaired SSD recordings remain deployment and consistency checks.
