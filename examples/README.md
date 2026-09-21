# Workflow examples

Run these commands from the repository root after [setup](../docs/getting-started.md).
Replace `/path/to/...` with your local asset paths. Examples 1–4 invoke tested package
commands and do not duplicate implementation logic. The scripts in section 5 are the
declared exception, explained there. `runs/` and `data/` are ignored by Git.

## 1. Train eight IRCNN penalties

```bash
uv run --frozen gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --output runs/ircnn-pilot
```

Use `--device cpu` on a CPU host. [Protocol 007](../protocols/007-ircnn-parameter-learning.md)
fixes the procedural examples and budget. Outputs include `checkpoint.pt` (resume state),
`selected.pt` (validation-selected scalars) and `report.json`. CNN weights stay frozen.
This command does not train on a public dataset or your SSD images.

To pause and resume in separate output directories:

```bash
uv run --frozen gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --stop-after-epochs 4 --output runs/ircnn-partial
uv run --frozen gyrorestore learn-penalties --checkpoint /path/to/ircnn_gray.pth \
  --device mps --resume runs/ircnn-partial/checkpoint.pt --output runs/ircnn-resumed
```

## 2. Run the real-camera transfer smoke

```bash
uv run --frozen gyrorestore smoke-real --root /path/to/capture_20251215_120113 \
  --checkpoint /path/to/ircnn_gray.pth --method ircnn --device mps \
  --parameters runs/ircnn-pilot/selected.pt --output runs/ircnn-real
```

Omit `--parameters` for fixed IRCNN. Outputs include raw/restored TIFFs, a mask, motion field,
preview and diagnostics. This uses the declared provisional assumptions in
[Protocol 006](../protocols/006-real-capture-smoke.md); it is not physical calibration.

## 3. Restore an eligible calibrated frame with DPIR

```bash
uv run --frozen gyrorestore intake --root /path/to/capture \
  --calibration /path/to/calibration.json --identity /path/to/identity.json \
  --output runs/calibrated-manifest.json
uv run --frozen gyrorestore restore --root /path/to/capture \
  --manifest runs/calibrated-manifest.json --frame-id 7 \
  --motion-source gyrodeblurnet --method dpir --checkpoint /path/to/drunet_gray.pth \
  --device mps --output runs/calibrated-frame7
```

Create the `runs` parent directory first for the manifest. Eligibility requires accepted
calibration and dataset identity evidence; current SSD smoke assumptions do not satisfy it.
The calibrated CLI currently exposes DPIR, while IRCNN uses the pilot and smoke interfaces.

## 4. Evaluate the original RGB network

```bash
uv run --frozen gyrorestore prepare-gyroblur --root /path/to/GyroBlur-Synth/test \
  --output runs/test-manifest.json
uv run --frozen gyrorestore gyrodeblur --manifest runs/test-manifest.json \
  --checkpoint /path/to/ckpt_gyroblur_synth_epoch_300.pt \
  --device mps --output runs/gyroblur-test
```

Create the `runs` parent first. Preparation expects 640 matching IDs by default, under
`avg_blur`, `sharp`, and `camera_motion_field`. `--expected-count 1` enables a subset smoke,
not a full benchmark claim. The evaluator uses the authors' RGB scoring convention and
retains failed IDs. See [the integration guide](../docs/gyrodeblurnet-integration.md).

[Controlled natural-image diagnostics](natural-feasibility.md) reproduce Protocols 012–013.

## 5. Acquisition and diagnostic scripts, outside the coverage gate

`fetch_gyroblur.py`, `visualize_case.py`, `tune_on_train.py`, `pose_density_deficit.py`,
`derive_sigma.py`, `discrepancy_origin.py`, `schedule_headroom.py` and
`trace_stages.py` carry their own logic rather than only calling the CLI, so they sit outside
`tests/test_repository.py`'s per-module test and `docs/code-map.md` invariants. That placement
is a decision, not an oversight, and it is bounded: `fetch_gyroblur.py` is the only one of the
five that admits bytes to the dataset or writes anything the project later reads, and **every
byte it admits is validated by tested package code**. It delegates download, format checking,
atomic rename and hashing to `public_asset.fetch`, adding only Drive-specific folder enumeration
and throttle retry; it writes no manifest of its own, because `prepare-gyroblur` already owns
that shape. The reason not to promote it to `src/` is that its folder listing is a regex over an
undocumented Google endpoint: testing that means pinning markup we do not control, which yields
a passing check that proves nothing and breaks on any page reflow. The other six only read,
score and render. All seven import `LUMA` and `K` from `gyrorestore.input_audit` rather than
restating them: the luminance weights decide every PSNR and SSIM this project reports, and they
get one home.

`trace_stages.py` scores every intermediate of the eight-stage loop — after the data step and
after the prior step — by wrapping each denoiser, so the real loop runs unmodified. Its
`--cases` default is **train only**. The test arm exists but must be typed explicitly: scoring
it spends permanent disclosure and produces per-stage numbers that cannot be un-seen when
choosing a stage count or a σ, and Protocol 008 bars parameter search there.

`tune_on_train.py` sweeps **training** cases only. Protocol 008 forbids parameter search on
the test split, and `train/` ships no `camera_motion_field`, so its operator is built from the
raw gyro window. Results from it are exploratory; no setting is adopted from them.
Pass `--spacing` to build that operator at a pose density instead of the nine raw samples,
so σ is swept at the density the run being tuned will actually use.

```bash
# Fetch the public release into the untracked data/ directory. Resumable.
uv run --frozen python examples/fetch_gyroblur.py --split test --root data

# Write the manifest with the package's own tested writer, which owns the key names
# ("blur", "sharp", "field") that every consumer indexes.
uv run --frozen gyrorestore prepare-gyroblur --root data/GyroBlur-Synth/test \
  --output runs/test-manifest.json

# Render one case: target, blurred input, restored output, residual, decoded motion field.
uv run --frozen python examples/visualize_case.py --manifest runs/test-manifest.json \
  --profile /path/to/spatial_profile/output --output runs/case000001
uv run --frozen python examples/visualize_case.py --selfcheck

# Exploratory schedule diagnosis on training cases.
uv run --frozen python examples/tune_on_train.py --checkpoint /path/to/ircnn_gray.pth \
  --cases 000001,000002 --output runs/tune-train.json

# Same sweep at a pose density rather than the nine raw samples.
uv run --frozen python examples/tune_on_train.py --checkpoint /path/to/ircnn_gray.pth \
  --cases 000001,000002 --spacing 3.0 --output runs/tune-train-spacing3.json

# Pilot for operator-conditioned scheduling: does the best data/prior balance vary
# across cases, and does it correlate with any operator descriptor? Either answer can
# close the proposed mechanism before it is built.
uv run --frozen python examples/schedule_headroom.py --checkpoint /path/to/ircnn_gray.pth \
  --cases 16 --output runs/schedule-headroom.json
uv run --frozen python examples/schedule_headroom.py --selfcheck

# Is the forward-model discrepancy geometric or radiometric? Decides whether calibration
# refinement is aimed at the right error term. No restoration, no checkpoint.
uv run --frozen python examples/discrepancy_origin.py --limit 12 --output runs/origin.json
uv run --frozen python examples/discrepancy_origin.py --selfcheck

# Re-derive the assumed noise level. Stage one measures sigma and needs no checkpoint;
# stage two picks the multiplier by discrepancy, never by score.
uv run --frozen python examples/derive_sigma.py --floors --limit 40 \
  --output runs/sigma.json
uv run --frozen python examples/derive_sigma.py --selfcheck

# Protocol 013's temporal anomaly: does the denser arm fit the data better and score worse?
uv run --frozen python examples/pose_density_deficit.py --checkpoint /path/to/ircnn_gray.pth \
  --output runs/pose-density-deficit.json --predictions runs/pose-density-predictions
uv run --frozen python examples/pose_density_deficit.py --selfcheck

# Does density help less where the forward floor is already low? Exploratory support
# only -- the deciding test is re-running the selection at the re-derived sigma.
# Reads the selection's report; computes no restorations, so it needs no checkpoint.
uv run --frozen python examples/density_floor_coupling.py --report runs/spacing-selection.json \
  --output runs/density-floor-coupling.json
uv run --frozen python examples/density_floor_coupling.py --selfcheck

# Per-stage trace: score every data-step and prior-step intermediate. Train by default.
uv run --frozen python examples/trace_stages.py --checkpoint /path/to/ircnn_gray.pth \
  --cases train:000001 --output runs/trace.json
```

`train/` holds 5,500 released images against 14,600 declared gyro windows; `test/` holds 640
complete triples. Fetched assets stay in `data/`, never in Git.
