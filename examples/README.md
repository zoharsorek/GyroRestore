# Experiment scripts

Each script states its rule in its docstring, and that rule was committed before the script's
first run. Results are summarised in the [progress record](../docs/PROGRESS.md). All
GyroBlur-Synth experiments use the training split only. Run them from the repository root
after [setup](../docs/getting-started.md).

| Script | Question | Report |
|---|---|---|
| `fetch_gyroblur.py` | Download and verify GyroBlur-Synth assets | — |
| `path_alignment.py` | Our SO(3) H vs the released generator, forward floor | `reports/path-alignment.json` |
| `forward_ablation.py` | Attribute the gain: integration, stream context, colour space, light-source exclusion | `reports/forward-ablation.json` |
| `zero_shot_count.py` | Pose count from our own H vs the borrowed count | `reports/zero-shot-count.json` |
| `sigma_noisy.py` | Data-term σ with RSBlur noise | `reports/sigma-noisy.json` |
| `h_restoration_check.py` | Old H vs new H under a fixed DPIR restorer | `reports/h-restoration-check.json` |
| `cg_cap_check.py` | Does a 300-step CG cap fix stage-1 non-convergence? | `reports/cg-cap-check.json` |
| `blind_axes.py` | Zero-shot camera–IMU axis mapping from blurred images | `reports/blind-axes.json` |
| `error_budget.py` | Forward-floor cost of each physical error source | `reports/error-budget.json` |
| `regime_headroom.py` | Could a gyro-regime classifier choose a better H? | `reports/regime-headroom.json` |
| `axis_timing_gate.py` | Drone (bonus): axis mapping and timing from frame registration | `reports/axis-timing-gate/` |

Typical invocation:

RecipeNet diagnostic §38 (requires the §37 cached training samples and pinned local
checkpoints; creates a new output directory, without reading evaluation datasets):

```bash
uv run --frozen python examples/s38_one_frame.py --out /path/to/new/s38-one-frame
```

Matched-exposure 16-frame comparison (same §37 cached development samples, 8000
updates per arm; see 019 §39 for the fixed evaluation rules):

```bash
uv run --frozen python examples/s39_matched_exposure.py --out /path/to/new/s39-matched-exposure
```

Multi-corruption diagnostic §40 rebuilds 80 full-frame inputs and compares equal
32000-update single-draw/four-draw heads, preserving a new final development draw:

```bash
uv run --frozen python examples/s40_multi_corruption.py --out /path/to/new/s40-multi-corruption
```

Fixed-head diagnostics using §40 checkpoints (development probes, not real-image tests):

```bash
uv run --frozen python examples/s41_component_ablation.py --out /path/to/new/s41-component-ablation
uv run --frozen python examples/s42_record_transfer.py --out /path/to/new/s42-record-transfer
uv run --frozen python examples/s43_timing_control.py --out /path/to/new/s43-timing-control
```

Prepare and validate §44 locally; these commands do not launch cloud compute:

```bash
uv run --frozen python examples/s44_compute_smoke.py --prepare --payload /path/to/s44_payload.pt
uv run --frozen python examples/s44_compute_smoke.py --payload /path/to/s44_payload.pt \
  --device cpu --out /path/to/new/s44-cpu-smoke
```

The proposed CUDA job is `jobs/s32_fast/s44_smoke.json`. Only after explicit approval
of its cost quote and committing the reviewed code, launch through
`WORKROOT=/path/to/scratch bash jobs/s32_fast/launch_s44_reviewed.sh UNIQUE_SESSION`.
This wrapper adds a 35-minute watchdog covering setup/upload as well as execution;
the GPU timing/parity check is not a larger scientific training run.

Native MPS passed §44. The broader §45 pilot runs locally without a cloud launch:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 uv run --frozen python examples/s45_broader_pilot.py \
  --canonical-support --out /path/to/new/s45-broader-pilot
```

§46 found one CPU/MPS validity-mask disagreement on case451. Canonical support
constructs that mask on CPU and retains MPS image operations; all three registered
repair checks passed. To repeat the stopped §45 selection exactly, additionally pass
`--selection-file /path/to/original/selection.json`; keep the new output directory distinct.

```bash
uv run --frozen python examples/path_alignment.py --root data/GyroBlur-Synth --limit 40
uv run --frozen python examples/h_restoration_check.py --root data/GyroBlur-Synth \
  --checkpoint /path/to/drunet_gray.pth --limit 16 --device mps
```

Native-input RecipeNet + bounded image-conditioned PMA pilot (019 §47):

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 uv run --frozen python examples/s47_joint_native.py \
  --out /path/to/new/s47-joint-native
```

Uses existing §40/§45 training caches; keeps development and benchmark records out
of training. The zero-field GDN ablation is not a dedicated blind deblurring baseline.

For all eligible original training records plus the cached corruption draws,
use `--expanded`; add `--detail` to extract image features before spatial pooling
(019 §§48–49). Always use a new output directory. Analyze saved endpoints with:

```sh
uv run --frozen python examples/s48_native_attribution.py --run /path/to/completed/run
uv run --frozen python examples/s48_training_probe.py --run /path/to/completed/run
```

Matched limited backbone adaptation and calibration-only real evaluation (019 §50):

```sh
uv run --frozen python examples/s50_joint_finetune.py --out /path/to/new/s50-run
```

Runs backbone-only, joint RecipeNet/PMA, and matched frozen-backbone controls.
Uses CPU deformable-convolution backward and MPS modules. Real outputs use only
10 calibration scenes, with exact released-field anchoring; no-reference scores
are descriptive. The runner verifies all non-allowlisted backbone tensors remain
unchanged and saves blinded comparison strips plus separate keys.

### §51 Astra direct edits (no training)

`s51_astra_edits.py` contains the opt-in mass-aware SAB proposed and implemented
by GPT-6 Astra. `s51_evaluate.py --branch native --out DIR` evaluates the §50 native
checkpoint on dev8 and real calibration10; `--branch chain` evaluates the original
§32 chain on dev8. Fixed candidates and the 100-restorer-forward budget are in
`reports/s51-preregistration.json`. `s51_summarize.py` aggregates the canonical SSD
run and produces blinded real strips. The branches have different motion interfaces
and scoring regions; only within-branch deltas are comparable. No candidate promoted.

### §52 Unified native chain

```sh
uv run --frozen python examples/s52_unified_train.py --smoke --out /path/to/new/smoke
uv run --frozen python examples/s52_unified_train.py --out /path/to/new/full-run
```

One model/state dict contains RecipeNet → bounded native PMA → GDN → DRUNet trust
blend → refiner. Training uses CPU GDN autograd and MPS modules; frozen DRUNet still
passes input gradients. `reports/s52-preregistration.json` fixes the two-arm pilot,
training data, development gate, and reserved benchmarks. The matched zero-field
control is an ablation, not an independent single-image SOTA baseline. The denoiser
and refiner initially preserve GDN's output; the refiner is freshly initialized for
this input distribution. All saved endpoints are reloaded before evaluation.

For inference, `gyrorestore.unified.load_unified(path, expected_sha256=sha,
module_device="mps")` loads the complete checkpoint without the old initialization
files. It accepts the prepared frame dictionary used by the runner; under
`torch.no_grad()`, `model(item)["final"]` is linear RGB. PMA and deformable
convolution stay on CPU for full-frame compatibility. Use `s52_summarize.py` for
the canonical run's paired development gate and blinded real-image strips.

### §53 Component-readiness audit

`s53_component_audit.py` uses the fixed plan in
`reports/s53-component-audit-plan.json` to verify initialization/training state,
raw logs, and component removal effects on reused development crops.
`s53_fit_trust.py` follows `reports/s53-trust-fit-plan.json`: only the denoiser
trust scalar is fitted on16 existing training examples, then the fixed endpoint
is evaluated on development8 and real calibration10. Neither script replaces
the original model or accesses sealed data. See `reports/s53-readiness.json` for
the distinction between validated mechanics and unproven component optimality.

### §54 staged component optimization

`examples/s54_staged_chain.py --out <new-SSD-directory>` runs the fixed schedule
in `reports/s54-preregistration.json`; add `--smoke` for the two-example mechanics
check. It freezes published GDN and DRUNet, excludes unused RecipeNet uncertainty,
warms up RecipeNet/PMA separately, then trains their joint image path and independent
post stages. A post-only control uses the same fresh refiner, scalar schedule and
sample order. Every epoch visits all 421 training draws. Fixed probes, per-step
logs, optimizer states and complete model checkpoints are retained. The two final
endpoints receive descriptive real calibration10 evaluation; sealed69 remains
untouched. `examples/s54_summarize.py --out <directory>` summarizes completed full
runs without choosing a checkpoint from development scores.

### §56 two PMA roles in the original model-based chain

```bash
.venv/bin/python examples/s56_dual_pma.py --out '<new SSD smoke directory>'
.venv/bin/python examples/s56_dual_pma.py --plan reports/s56-pilot-plan.json --out '<new SSD pilot directory>'
```

Requires the existing §32 checkpoint, pinned DRUNet weights, §40 training caches,
and canonical §45 development caches. Runs CG/DRUNet on MPS and FFT refiner/PMA
on CPU. It preserves one solve/denoise stage and the original gamma/noise-map
interface. The four arms are baseline, descriptor-only, reweight-only and both;
RecipeNet, predictor and refiner train identically in all arms. The fixed pilot is
64 updates per arm, not a convergence experiment. Every solver must converge
before an update; the fixed central scoring mask must stay geometrically valid.

Checkpoints contain all trainable chain and PMA weights plus optimizer state;
frozen DRUNet remains an external pinned dependency. Reconstruct with
`initialized(arm)`, then load `checkpoint['state_dict']` with `strict=False`,
requiring that the only missing keys start with `chain.drunet.`. Do not infer
real-image quality from the synthetic pilot. Held-out benchmark data is unused.

After a completed pilot, run `examples/s56_verify.py --out <pilot directory>`
to hash-check and reload all four endpoints, verify unchanged disabled branches,
confirm that each enabled attention pool trained, and reproduce one development
score per checkpoint. Then `examples/s56_summarize.py --out <pilot directory>`
writes the retained report, including negative outcomes and within-combined
component removals. Frozen DRUNet is loaded from its pinned original asset.

### §57 filters on the original real-output gallery

```bash
.venv/bin/python examples/s57_output_filters.py --out /absolute/new/output-directory --device mps
.venv/bin/python examples/s57_filter_gallery.py --out /absolute/new/output-directory
```

Uses the exact saved `benchmarks/r20-gallery` PNGs: 20 already-exposed monitor
scenes, not sealed69. Produces41 settings across15 filter families (820 filtered
PNGs), keeps60 original/reference PNGs, and builds an offline `index.html` viewer
with linked crops, a wipe and an all-filter overview. These are independent
post-filters of the original display image; filters are never chained together.
Only the explicit linear-light controls decode/re-encode gamma. The optional-in-
concept but included-in-this-sweep DRUNet post-filter uses the pinned pretrained
colour model with already-encoded RGB and sigma/255, without double gamma.
No images are uploaded. Ripple and gradient energies are descriptive, not quality
scores. Every parameter setting is retained; there is no automatic winner.

### Operator sampling diagnostic (§58)

```bash
.venv/bin/python examples/s58_sampling.py --out ../artifacts/operator-sampling --device mps
```

Two existing monitor crops (027/063), 64-pixel halos, four sampling arms,
matched masks/noise/schedules, both one and eight DPIR stages. Saves linear
outputs and final pre-denoiser solves, display-encoded panels and convergence
records. Spatial quadrature assumes a box pixel response on a bilinear image;
it smooths even the identity operator. This is an exploratory model change,
not a proven cure for aliasing. The one-stage control is the first DPIR stage,
not the trained RecipeNet/PMA/refiner chain.

### Pixel-displacement penalty and spatial Wiener diagnostic (§59)

```bash
.venv/bin/python examples/s59_wiener.py
.venv/bin/python examples/s59_displacement.py
```

Both create fresh artifact directories under `../artifacts`. The Wiener sweep
uses the full spatially varying operator on the two §58 real crops, plus a
known training sharp image rendered with that operator (matched-model sanity
controls, not transfer evidence). It saves unclipped linear inversions and
encoded visualizations. No learned component enters those inversions.

The matched 32-step training pilot enables RecipeNet and operator PMA, freezing
the predictor, DRUNet and refiner. It compares zero penalty with 0.001 times the
sum of pixel-squared position correction and exposure transport costs on a
17×17 fixed grid. Nominal gyro geometry is a trust anchor, not ground truth;
the penalty can oppose a legitimate calibration correction. The descriptive
PMA stays disabled because §56 regressed, isolating the operator change.

### Naive displacement-histogram PSF (§60)

```bash
.venv/bin/python examples/s60_histogram.py
```

Creates `../artifacts/histogram-psf` with two full real monitor frames, global
PSFs, one/eight-stage gamma-wrapped DRUNet outputs, separate frozen-refiner
outputs after one stage, and a five-strength Wiener sweep. The central-grid
histogram follows `version_0`'s approach; camera geometry remains current.
Legacy-width bins and exact one-pixel bins are both retained. FFTs accelerate
zero-boundary linear convolution; they do not impose circular image boundaries.
RecipeNet/PMA are bypassed for this fixed naive-operator intervention, and the
predictor is replaced by the fixed original DPIR schedule. No retraining occurs.

- `s61_ringing.py` / `s61_verify.py`: strong-ringing monitor regions 002/053/089,
  matched spatial/frozen-local/histogram operators with fixed DRUNet and Wiener.
  Run from repository root; requires MPS, prepared data and original SSD gallery.
  Output: `../artifacts/ringing-operator-comparison/index.html`.

- `s62_operator_spectrum.py`: MPS RecipeNet + CPU exposure PMA operator-only pilot.
  Run from repository root with the existing SSD development assets. Compares
  calibration, forward-pixel and forward-pixel-plus-PSD training; all downstream
  weights are frozen. Output: `../artifacts/operator-spectral/`.

- Exact-render supervision control: run `s62_operator_spectrum.py --steps 512
  --target matched --tag s63 --out ../artifacts/operator-spectral-matched`.
  Network inputs remain fixed; only the forward supervision target changes.
  `s63_operator_probe.py` compares the extended observed-target and matched-target
  checkpoints using identical Rademacher probe images. `s62_verify.py` verifies
  all retained runs and isolated PSD gradient paths on MPS.

- `s64_direct_operator.py`: fit physical corrections directly on the eight reused
  paired development examples; compares observed/exact-render targets, PSD and
  pivot/exposure flexibility. Requires existing SSD assets; fits run on CPU.
  After completion, `s64_restore.py` uses MPS for frozen-chain restoration and
  writes `../artifacts/direct-operator-fit/index.html`. Sharp GT is used for
  fitting, so these are diagnostic fits, not a deployable real-image method.

  Use `s64_restore.py --resume --case CASE` to resume saved restoration rows in
  a fresh MPS process. `s64_report.py` verifies the completed comparison and
  generates the operator-error figure. Failed first-attempt source/log retained.

- `s65_strong_blur.py --case CASE` (2515 or 3568): exact-operator clean/noisy
  controls for persistent strong-blur artifacts. Run each case in a fresh MPS
  process; output `../artifacts/strong-blur-exact-control/index.html`.

- `s66_forward_check.py` then `s66_verify.py`: CPU per-pixel/channel forward
  fidelity audit on eight reused paired cases; original avg_blur and cached
  augmented Y are separate targets. `../artifacts/forward-pixel-audit/index.html`
  contains error maps; `.pt` files retain every channel/pixel and mask.

- §67 reusable evidence: `s67_residual_attribution.py`, `s67_summarize.py`, then
  `s67_verify.py` from repository root (CPU, existing SSD cache required only
  for generation). Outputs `../artifacts/forward-attribution-v1/`, including
  gallery, source context, README, checksums and tensor-only cases. Generator
  refuses to overwrite v1. For reuse, add that directory to Python's import
  path and use `from bundle import load_case; data = load_case(root, 3568)`.
  The loader and saved operator snapshot require only PyTorch, not SSD inputs
  or custom Geometry objects. No fitting, training or deconvolution is run.

- §68 fixed-H inverse controls: run `s68_fixed_h.py --prepare`, then
  `s68_fixed_h.py --all`, then `s68_report.py` from repository root. Requires MPS,
  `../weights/drunet_color.pth` and the existing §67 tensor bundle. Output:
  `../artifacts/fixed-h-stage-comparison-v1/`. Compares fixed1/4/8-stage
  CG→DRUNet with matched terminal settings and a separate original-start1
  control. Every raw/denoised stage, solve status, mask, observation and seed is
  retained. No calibration/PMA/refiner, training or real benchmarking occurs.
  Conditions run in fresh MPS processes; completed reports are verified and
  skipped on resume. Preparation refuses overwrite; source changes fail the
  frozen-plan check. Saved `.pt` files use tensor/primitives for safe reuse.
  After the secondary `s68_cpu_check.py`, `s68_verify.py --seal` records the
  initial checksum index. For existing results, `s68_verify.py` is read-only;
  its saved source copy also runs standalone with `--root /path/to/bundle`.

- §69: `s69_fixed_h.py --prepare`, then `--all`, then `--cpu`, followed by
  `s69_report.py`. Requires S68 saved inputs and pinned DRUNet. Compares tighter
  solves and independent early-rho/late-sigma floors, retaining every failure.
  Output: `../artifacts/fixed-h-regularization-v1/`; frozen MPS stencil arrays
  allow CPU float64 arithmetic with exactly the same discrete H coefficients.
- §70: `s70_real.py --prepare`, then `--all`, then `s70_score.py` (may run while
  MPS jobs finish), then `s70_report.py`. Uses exactly the20 monitor scenes in
  `reports/gbr-splits.json`, full frames, unchanged observations, no calibration
  or sealed evaluation. Output: `../artifacts/real-development-stages-v1/`.
  Compares current1/8 with cached published GDN and the previous8-stage gallery.
  No real sharp GT or PSNR; NR metrics remain descriptive.
  `s69_s70_verify.py --root PATH --seal` records an initial seal for either
  completed artifact; omit `--seal` for read-only standalone verification.

S70 metric correction: run `s70_metric_correction.py` after scoring and before
reporting. This preserves original scores and uses cached default MATLAB NIQE
parameters; the inherited S50 explicit standard-NIQE override was incorrect.
