# Getting started

## Environment

Use Python 3.11–3.13 and uv. From the repository root:

```bash
uv sync --frozen --extra dev
uv run --frozen gyrorestore --help
uv run --frozen pytest
```

The lockfile pins the environment. `.venv` is the default; an existing local installation
may use `export UV_PROJECT_ENVIRONMENT=.venv-research`. Use that variable consistently.
Linux/Windows resolve the CPU PyTorch index. Apple Silicon uses the native macOS package.

Pass `--device mps` for supported restoration/learning commands on Apple Silicon and
`--device cpu` elsewhere. MPS runs require available hardware and
`PYTORCH_ENABLE_MPS_FALLBACK` unset or disabled. Calibration computations remain on CPU.
The tiny penalty pilot runs on MPS; that is not a full-resolution training memory guarantee.

## Published assets

Keep these downloads outside the repository. Loaders verify the expected hashes before use.
Check the [asset registry](../configs/external-assets.json) and [reuse record](licensing.md).

| Workflow | Required asset |
|---|---|
| Frozen or trainable-penalty IRCNN | [ircnn_gray.pth](https://github.com/cszn/KAIR/releases/download/v1.0/ircnn_gray.pth) |
| DPIR comparison | [drunet_gray.pth](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth) |
| Original RGB GyroDeblurNet | Authors' repository checkpoint at revision `ff8beec5d0af6e8e132bbff1db19ce46247ce869` |

For the RGB checkpoint, clone the [authors' repository](https://github.com/hmyang0727/GyroDeblurNet),
check out the pinned revision, and use `ckpt_gyroblur_synth_epoch_300.pt`. Follow its README
for the official GyroBlur-Synth dataset. Data and model weights are not included here.
The IRCNN procedural pilot needs only its weight bank, not public training images.

## Choose a workflow

[Examples](../examples/README.md) distinguish procedural training, provisional real-camera
execution, calibrated restoration and official RGB evaluation. These commands have different
scientific meanings: successful execution alone does not establish calibrated recovery.
Every run needs a fresh output path. Preserve its report and checkpoints together.

A wrong checkpoint hash is an asset mismatch; obtain the pinned asset rather than weakening
the check. A failed calibration gate means evidence is missing from the manifest.
A data-solve failure must be diagnosed before changing a frozen experiment budget.
