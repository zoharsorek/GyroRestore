# GyroRestore

**Gyro-guided, spatially varying image deblurring with published priors.**

[Get started](docs/getting-started.md) · [Examples](examples/README.md) ·
[Results](docs/results.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

GyroRestore connects the original **GyroDeblurNet (CVPR 2025)** motion generator to
model-based non-blind restoration with **IRCNN (CVPR 2017)**. The gyro-derived blur
operator supplies the physical data model; frozen denoisers supply the image prior.
**DPIR/DRUNet** is a separate published comparison. CPU and Apple MPS are supported.

```mermaid
flowchart LR
    G[Gyro + camera geometry + exposure] --> C[GyroDeblurNet motion generator]
    C --> A[Spatial blur operator and adjoint]
    A --> H[HQS data solve + frozen IRCNN]
    B[Blurred grayscale image] --> H
    P[Fixed or learned stage penalties] --> H
    H --> R[Restored image + mask + diagnostics]
```

## Status

The two components are integrated. Eight scalar penalties were trained on MPS, and both
fixed and learned IRCNN passed a real-capture smoke test. On four held-out procedural
pairs, learned IRCNN improved on fixed IRCNN but lost to shared-scalar tuning and DPIR.
Full public-benchmark reproduction, validated camera calibration and near-SOTA results
remain pending. See [measured results and limits](docs/results.md).
The [full-image benchmark stage](docs/full-image-benchmark.md) has started: acquisition is
incomplete. The [54-case baseline and solver diagnosis](docs/solver-diagnosis.md) now
separate numerical convergence evidence from restoration-quality claims.
The [physical-input audit and shuffled control](docs/physical-input-audit.md) show that
matching motion helps, while input-model mismatch and restoration quality remain unresolved.
[Training-data intake](docs/training-data-intake.md) has begun; the independent validation
split and controlled natural-image experiments remain pending.

## Install

Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/) are required. From the repository root:

```bash
uv sync --frozen --extra dev
uv run --frozen gyrorestore --help
```

The default environment is `.venv`. If using another environment directory, set
`UV_PROJECT_ENVIRONMENT` consistently. Apple Silicon uses native PyTorch MPS when
`--device mps` is selected; unavailable MPS or global CPU fallback is rejected.
See [setup and external weights](docs/getting-started.md).

## Run

The first parameter-learning experiment uses controlled procedural pairs. Obtain the
hash-pinned IRCNN bank described in the setup guide, then run:

```bash
uv run --frozen gyrorestore learn-penalties \
  --checkpoint /path/to/ircnn_gray.pth --device mps --output runs/ircnn-pilot
```

Only eight HQS penalties are trained; pretrained denoiser weights remain frozen.
[Examples](examples/README.md) cover CPU use, resume, real-capture inference and the
published RGB evaluator. Outputs must use a new directory. Data and weights stay outside Git.

## Repository map

| Directory | Purpose |
|---|---|
| `src/gyrorestore/` | Physics, published-method adapters, restoration and experiment runners |
| `src/gyrorestore/_vendor/` | Verbatim upstream code, licenses and checksum manifests |
| `tests/` | Dedicated tests and independent numerical references |
| `examples/` | Commands for supported workflows |
| `docs/` | Setup, architecture, results, research plans and historical records |
| `protocols/` | Acceptance criteria specified before experiments |
| `configs/`, `manifests/` | Dataset properties, asset provenance and eligibility |
| `reports/` | Machine-readable measured evidence |

Run development checks with the commands in [CONTRIBUTING.md](CONTRIBUTING.md).
Every production module has a [written justification](docs/code-map.md) and a dedicated test.

## Citation and reuse

Please cite the upstream methods relevant to your experiment:

- Yang et al., [Gyro-based Neural Single Image Deblurring](https://hmyang0727.github.io/GyroDeblurNet/), CVPR 2025.
- Zhang et al., [Learning Deep CNN Denoiser Prior for Image Restoration](https://openaccess.thecvf.com/content_cvpr_2017/html/Zhang_Learning_Deep_CNN_CVPR_2017_paper.html), CVPR 2017.
- Zhang et al., [Plug-and-Play Image Restoration with Deep Denoiser Prior](https://github.com/cszn/DPIR), TPAMI.

[CITATION.cff](CITATION.cff) identifies this software; no thesis publication is claimed.
Original code remains rights-reserved under [LICENSE](LICENSE). Third-party notices are
preserved; code, checkpoint and dataset terms are recorded separately in
[reuse documentation](docs/licensing.md). Public availability is not a blanket license grant.
