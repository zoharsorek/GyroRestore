# GyroRestore

**Gyro-derived spatially varying blur operators for model-based single-image deblurring.**

[Progress record](docs/PROGRESS.md) · [Get started](docs/getting-started.md) ·
[Examples](examples/README.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

Component 1 turns gyro rates, exposure timing and intrinsics into an explicit blur operator
H and its exact adjoint, zero-shot. Component 2 restores the image with an established
unrolled algorithm and a published prior: DPIR/DRUNet now, deepinv linearized ADMM planned.
The evaluation targets public paired gyro datasets (GyroBlur-Synth, GyroVD). The lab's
drone captures are a bonus track.

```mermaid
flowchart LR
    G[Gyro + exposure + K] --> C[SO3 integration, zero-shot pose count]
    C --> A[Blur operator H and exact adjoint]
    B[Blurred linear image] --> R[Unrolled restorer + frozen prior]
    A --> R
    R --> X[Restored image + convergence diagnostics]
```

## Status

- The published GyroDeblurNet benchmark is reproduced: 27.2759 dB / 0.780203 SSIM on all 640
  test images.
- The rebuilt H reproduces the dataset's blur 26 % more accurately than the released
  generator, and improves DPIR restoration by +0.91 dB [0.51, 1.35] on training cases.
- The primary hypothesis (Protocol 002) is not yet tested.

The [progress record](docs/PROGRESS.md) is the single source for results, decisions, open
blockers and references.

## Install and test

Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --frozen --extra dev
uv run --frozen pytest
```

Published weights and datasets stay outside Git; see [setup](docs/getting-started.md).

## Repository map

| Directory | Purpose |
|---|---|
| `src/gyrorestore/` | Physics, published-method adapters, restoration |
| `src/gyrorestore/_vendor/` | Verbatim upstream code, matrices, licenses and checksum manifests |
| `tests/` | Dedicated tests and independent numerical references |
| `examples/` | Current experiment scripts, each with its rule committed before its run |
| `docs/` | Progress record, setup, design, code map, licensing |
| `protocols/` | Pre-registered acceptance criteria |
| `reports/` | Machine-readable evidence cited by the progress record |

## Citation and reuse

Please cite the upstream methods relevant to your experiment: GyroDeblurNet (Yang et al.,
CVPR 2025), DPIR (Zhang et al., TPAMI), IRCNN (Zhang et al., CVPR 2017). Original code
remains rights-reserved under [LICENSE](LICENSE); third-party terms are recorded in
[licensing](docs/licensing.md).
