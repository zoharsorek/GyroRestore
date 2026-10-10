# Getting started

## Environment

Use Python 3.11–3.13 and uv. From the repository root:

```bash
uv sync --frozen --extra dev
uv run --frozen pytest
```

The lockfile pins the environment. Linux and Windows resolve the CPU PyTorch index; Apple
Silicon uses native MPS when a script is given `--device mps`. MPS requires
`PYTORCH_ENABLE_MPS_FALLBACK` unset. Geometry and metrics stay on CPU in float64.

## External assets

Keep downloads outside the repository. Loaders verify the expected hashes before use; see
the [asset registry](../configs/external-assets.json) and [licensing](licensing.md).

| Use | Asset |
|---|---|
| DPIR restorer | [drunet_gray.pth](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth) |
| DPIR reference and M0 initialisation (colour) | [drunet_color.pth](https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth) |
| IRCNN restorer (optional) | [ircnn_gray.pth](https://github.com/cszn/KAIR/releases/download/v1.0/ircnn_gray.pth) |
| GyroDeblurNet reproduction | the authors' checkpoint at revision `ff8beec5d0af6e8e132bbff1db19ce46247ce869` |
| GyroBlur-Synth / GyroBlur-Real | links in `src/gyrorestore/_vendor/gyrodeblurnet/README.md`; place under `data/GyroBlur-Synth` |
| GyroVD-Syn / GyroVD-Real | [Hugging Face rimchang/GyroDVD](https://huggingface.co/datasets/rimchang/GyroDVD) (CC BY 4.0) |

`data/` and `runs/` are ignored by Git. Every experiment writes to a fresh output path.
The current scripts are listed in the [examples](../examples/README.md).
