# Workflow examples

Run these commands from the repository root after [setup](../docs/getting-started.md).
Replace `/path/to/...` with your local asset paths. Examples invoke tested package commands;
they do not duplicate implementation logic. `runs/` is ignored by Git.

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
