# Reproducing the paper

Run from the repository root. Synthetic inference supports CUDA and MPS. The real-image inference profile requires MPS. The score tables and paired analyses also run on CPU. Use a directory outside the checkout for datasets, models and new results. The inference release evaluates frozen fitted parameters. The [GyroDeblurNet protocol audit](gdn-gyro-audit.md) documents the source comparison, the authors’ robustness experiments and our shared-input sensitivity test. The 320/80/80 readout split is recorded in [readout-split.json](records/readout-split.json).

## Inputs

1. Obtain the three-file selected model bundle from the project maintainers and set `MODEL_DIR` to its directory. Verify all three digests using the command in [MODEL.md](../MODEL.md).
2. Download GyroBlur-Synth and the S22 GyroBlur-Real release following the [authors’ dataset instructions](https://github.com/hmyang0727/GyroDeblurNet). Set `GYROBLUR_SYNTH` to the directory containing `train/`, `test/` and the gyro text files. Set `R_RAW` to the directory of released S22 captures and `R_PREP` to a separate destination for prepared real data.
3. For the pretrained baselines and the real quality metrics, use the files below. The last two paths are relative to the directory supplied to `--metric-weights`. Download them outside the repo and verify [upstream.sha256](upstream.sha256).

```bash
export UPSTREAM="$HOME/.cache/gyrorestore/upstream"
mkdir -p "$UPSTREAM/checkpoints" "$UPSTREAM/pyiqa"
manifest="$PWD/reproduction/upstream.sha256"
(
  set -e
  cd "$UPSTREAM"
  curl -fL --retry 2 -o gdn_synth_epoch300.pt https://raw.githubusercontent.com/hmyang0727/GyroDeblurNet/ff8beec5d0af6e8e132bbff1db19ce46247ce869/ckpt_gyroblur_synth_epoch_300.pt
  curl -fL --retry 2 -o drunet_color.pth https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth
  base=https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main
  curl -fL --retry 2 -o checkpoints/cfanet_nr_koniq_res50-9a73138b.pth "$base/cfanet_nr_koniq_res50-9a73138b.pth"
  curl -fL --retry 2 -o pyiqa/niqe_matlab_params.mat "$base/niqe_matlab_params.mat"
  shasum -a 256 -c "$manifest"
)
```

## Main comparisons and figures

Choose an external `OUT` directory. A full run evaluates 640 synthetic frames and 99 real scenes. Each command accepts `--cases` for a shorter run and writes a new results directory. For a one-case check, append `--cases 000384` to the synthetic command or `--cases 002` to the real command. The synthetic comparison produces linear-RGB PSNR and SSIM for GDN, the hybrid core and the core with LightGBM. The real comparison measures TOPIQ and NIQE for the display-encoded observation and five restored outputs: GDN, the core, the core with LightGBM, and the identically sharpened GDN and core.

```bash
uv sync --frozen --python 3.12 --extra benchmark --extra raw --extra dev
export S_TEST="$GYROBLUR_SYNTH/test"
export GDN_CHECKPOINT="$UPSTREAM/gdn_synth_epoch300.pt"
export DRUNET_CHECKPOINT="$UPSTREAM/drunet_color.pth"
export OUT="$HOME/gyrorestore-results"
mkdir -p "$OUT"
.venv/bin/python tools/prepare_real.py "$R_RAW" "$R_PREP"
.venv/bin/python tools/paper_results.py synthetic "$S_TEST" "$OUT/synthetic" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --gdn "$GDN_CHECKPOINT"
.venv/bin/python tools/paper_results.py real "$R_PREP" "$OUT/real" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --gdn "$GDN_CHECKPOINT" --metric-weights "$UPSTREAM"
# Synthetic PSNR/TOPIQ agreement in the real-results discussion
.venv/bin/python tools/paper_results.py synthetic-agreement "$S_TEST" "$OUT/synthetic-agreement" --checkpoint "$MODEL_DIR/hybrid-selected.pt" --metric-weights "$UPSTREAM"
.venv/bin/python tools/scorecard.py
.venv/bin/python tools/paper_figure.py
(cd paper && tectonic main.tex)
```

The paper and its appendices compile together from `paper/main.tex`. To use Overleaf, upload the contents of `paper/` and select `main.tex` as the main document. To build a portable source archive with a generated bibliography and verify it by recompiling in an empty directory, run `.venv/bin/python tools/package_arxiv.py "$OUT/arxiv-source.tar.gz"`.

The two inference commands also generate the published comparison strips for synthetic frames 000470, 000117 and 000505 and real scenes 090 and 032. The scorecard and paired plot read the reference CSVs in `benchmarks/`. The [synthetic ablation scores](records/synthetic-ablations.csv) document the intermediate comparisons. For the wall times reported in both papers, see [Three-way timing on one T4](#three-way-timing-on-one-t4).

## Controlled inversion

The original analytic solver has a separate Python import root. Set it only for the analytic commands. Use the recorded gyro-selected crop, block and shard definitions to regenerate the controlled test. Each shard resumes by case ID. The four shards together cover the 640 cases.

```bash
analytic="$PWD/reproduction/analytic"
records="$PWD/reproduction/records"
for part in 0 1 2 3; do
  PYTHONPATH="$analytic/src" .venv/bin/python "$analytic/examples/s77_e1.py" run \
    --root "$GYROBLUR_SYNTH" --prep "$records/s77-e1-prep" --part "$part/4" \
    --out "$OUT/inversion" --device mps --drunet "$DRUNET_CHECKPOINT" --gdn "$GDN_CHECKPOINT"
done
PYTHONPATH="$analytic/src" .venv/bin/python "$analytic/examples/s77_e1.py" stats \
  --prep "$records/s77-e1-prep" --out "$OUT/inversion"
```

To reproduce the block-bootstrap intervals directly from archived per-case measurements, copy `records/s77-e1/all/rows_*.jsonl` into an empty output directory and run the same stats command there. Compare its `claims.json` with the archived file.

To extend the original 128-frame released-field control to all 640 test frames, run the official GDN checkpoint on each full released image and field, then score its unquantized prediction on the E1 crop using the original mask and display and linear definitions. The report joins these new scores to the archived solver rows and checks agreement on the original 128. The post-hoc extension gives a mean solver-minus-GDN display PSNR of −3.3523 dB (95% gyro-window bootstrap interval −4.2764 to −2.6372, 57/640 solver wins). On the original 128 cases, the MPS rerun and original GDN scores agree to 0.00019 dB in mean display PSNR, with a maximum absolute per-frame difference of 0.0053 dB. [Complete released-field crop scores](records/s77-released-field.csv)

```bash
PYTHONPATH="$analytic/src" .venv/bin/python "$analytic/examples/s77_official.py" score \
  "$GYROBLUR_SYNTH" "$OUT/s77-official.csv" --gdn "$GDN_CHECKPOINT"
PYTHONPATH="$analytic/src" .venv/bin/python "$analytic/examples/s77_official.py" stats "$OUT/s77-official.csv"
```

## Transfer and controls

The complete-test trajectory interventions and rotation scaling protocol are in [trajectory-control.md](trajectory-control.md). The [single-gain control](scalar-control.md) fits one backprojection gain on the original readout crops and tests it on both complete paired benchmarks. The pre-specified [external video test](gyrovd-test.md) follows the authors' official sequence and frame list.

The main synthetic figure uses IDs 000470, 000117 and 000505 (maximum, median-nearest and minimum paired PSNR change). The real figure uses the full 99-scene matched-finish comparison and displays IDs 090, 032 and 100. The first maximizes the TOPIQ change among joint wins. Among scenes outside the calibration and development groups, the second minimizes the sum of absolute deviations from each median change divided by its median absolute deviation. The third has the largest TOPIQ loss among sealed scenes where both metrics favor sharpened GDN. All crop coordinates are chosen from the observation as described in the runner.

### Isolating the core and matching the inversion inputs

The color-only control fits a bounded affine RGB update to the frozen initializer on the same two 256-pixel crops from each of the 320 readout-training frames used for the global gain. It uses the readout's inverse-MSE crop weighting, 0.005 ridge penalty, interior pixel sampling and 0.035 per-channel bound. The length-matched donor control keeps the initializer output and all 69 coefficients fixed and replaces only the correction trajectory before the trees. The full-test [core control scores](../benchmarks/core-controls.csv) join by frame to [scalar and measured-core scores](../benchmarks/scalar-gyroblur.csv). Use the 13 block labels in [the donor manifest](records/trajectory-donors.csv) for paired intervals (10,000 whole-group draws, seed 0, frame-weighted mean).

Use the unpacked lossless fit and test inputs described in [the scalar protocol](scalar-control.md). The first command uses MPS. The second uses CUDA and expects the official checkpoint named `synthetic.pth` alongside the frozen core files. Its final column uses the dataset's released motion field.

```bash
PYTHONPATH=src python tools/color_control.py "$INPUTS/train" "$MODEL_DIR/hybrid-selected.pt" "$OUT/color.json"
PYTHONPATH=src python tools/reviewer_controls.py "$INPUTS/test" "$MODEL_DIR" reproduction/records "$OUT/color.json" "$OUT/core-controls"
```

The [archived equal-crop GDN scores](records/equal-crop-fields.csv) cover all 640 frames. For the exact and simulated-perturbed fields in the inversion table, the following command runs only GDN on the original solver input crops. Both methods receive the same 384 × 384 image and are scored on its central 192 × 192 pixels. The archived support masks retain all 36,864 pixels for each frame. Pair the GDN scores by frame ID with the original solver's `std.ours.disp` in `records/s77-e1/all/rows_*.jsonl`.

```bash
PYTHONPATH=reproduction/analytic/src python reproduction/analytic/examples/s77_equal_crop.py \
  "$GYROBLUR_SYNTH" "$GYROBLUR_SYNTH/test" reproduction/records "$GDN_CHECKPOINT" "$OUT/equal-crop" --device cuda
```

## Three-way timing on one T4

Time pretrained GDN, GDN with the 69-coefficient hybrid core, and GDN with the same core plus the three RGB LightGBM models. The runner uses the official GDN checkpoint for all three methods. Over all 640 GyroBlur-Synth test frames, the published means are **460.5, 627.3 and 670.4 ms/frame**, respectively. The core adds 166.9 ms for the full-image physics correction. Computing features and applying the trees adds a further 43.1 ms. Differences use unrounded means.

**Run the benchmark.** From the repository root, use a single NVIDIA T4 with CUDA-enabled PyTorch and torchvision, the project dependencies, scikit-image and CuPy for your CUDA runtime. Set the paths below using the [input instructions](#inputs). The test directory must contain `avg_blur/000001.png` through `000640.png` and the corresponding `camera_motion_field/*.npy` files. The model directory must contain `hybrid-selected.pt`, `readout.npy` and `forest.npz`. Use a fresh output filename for each run.

```bash
export S_TEST="$GYROBLUR_SYNTH/test"
export GDN_CHECKPOINT="$UPSTREAM/gdn_synth_epoch300.pt"
export OUT="$HOME/gyrorestore-results"
mkdir -p "$OUT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONPATH=src python tools/time_synthetic_cuda.py \
  "$S_TEST" "$OUT/t4-three-way.csv" \
  --checkpoint "$MODEL_DIR/hybrid-selected.pt" --gdn "$GDN_CHECKPOINT"
```

The runner warms each method once on the first frame, then times each method once per frame at batch size one, cycling through all six execution orders. CUDA synchronization brackets each wall-clock measurement, from host-resident inputs to the returned 8-bit RGB image. File loading and scoring are outside the timed interval.

**Recompute the published means and overheads.** Run this command on any CPU using the [published record](records/t4-fast-three-way.csv). To summarize your own run, pass `"$OUT/t4-three-way.csv"` as the input filename.

```bash
python3 - reproduction/records/t4-fast-three-way.csv <<'PYTHON'
import csv
import sys
from statistics import mean

with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))
assert [int(row["frame"]) for row in rows] == list(range(1, 641))
gdn, core, trees = [mean(float(row[key]) for row in rows)
                    for key in ("gdn_ms", "core_ms", "trees_ms")]
print(f"GDN {gdn:.1f}, GDN + core {core:.1f}, GDN + core + LightGBM {trees:.1f} ms/frame")
print(f"Core adds {core-gdn:.1f} ms ({100*(core/gdn-1):.1f}% over GDN)")
print(f"LightGBM adds {trees-core:.1f} ms ({100*(trees/core-1):.1f}% over GDN + core)")
PYTHON
```

### Archived motion-field decoder checks

The [stage timings and output checks](records/t4-core-profile.csv) use native GyroBlur-Synth test frames 20, 60, …, 620. The profiling runner compares GDN alone with two implementations of motion-field decoding inside the same hybrid core. A separate instrumented pass synchronizes CUDA at stage boundaries. The residual timing category includes mask construction, transfers, normalization, gain selection and instrumentation overhead. Stage measurements and end-to-end comparisons are averaged separately.

Run on CUDA with CuPy, PyWavelets, OpenCV and scikit-image, using the same three core model files as the full-frame evaluator. The fast path fits on the original CPU sampling grid and checks every half-resolution field location in double precision on the GPU. Cases near or above the tolerance go through the original CPU verifier. The runner checks equality of the recovered homographies, rejects a corrupted field and compares 8-bit RGB output, PSNR and SSIM against two runs using the CPU field decoder. The verified decoder is the default for synthetic inference on CUDA.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONPATH=src python tools/profile_synthetic_cuda.py \
  "$GYROBLUR_SYNTH/test" "$MODEL_DIR/hybrid-selected.pt" "$GDN_CHECKPOINT" "$OUT/t4-core-profile.csv"
```

The [complete paired T4 comparison](records/t4-core-full640.csv) includes all 640 GyroBlur-Synth test frames in release order. Both arms run the same official eight-vector GDN and the same core weights. CPU-decoder-first and CUDA-decoder-first frames alternate, with a warm-up for each arm and CUDA synchronization at both timing boundaries. Each frame is timed once per arm. The first T4 session contributed 584 paired frames and the second contributed the remaining 56 after a fresh warm-up. Both arms for each frame were measured on the same device. File loading, metric computation and output comparison take place outside those boundaries. The measured wall time includes the CPU-to-GPU input transfers, GDN, the 81-pose correction and the return of an 8-bit image. PSNR and SSIM use the released sharp linear RGB targets. The `same_poses` column compares all 81 projection matrices byte for byte. The `changed` and `max_level` columns describe per-channel differences in the final uint8 images.

[Diagnostic replay records](records/t4-core-replay.json) cover all cases with an output-channel change above one 8-bit level, a PSNR change of at least 0.0001 dB or an SSIM change of at least 0.000001. The replay checks the two decoders give identical residuals, masks, poses and weights entering the CUDA transpose. It then reuses the original transpose sum for the fast path and checks exact output equality. Eight passes using the CPU field decoder on the same initial estimate quantify variation from CUDA atomic accumulation.

To reproduce the complete comparison, add `--full` to the profiling command and provide a new output CSV path.

Earlier hardware measurements are archived in the [T4 timing record](records/t4-latency.csv) and [Apple silicon timing record](records/gyroblur-synth-latency.csv).
