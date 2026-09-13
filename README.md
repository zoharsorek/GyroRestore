# GyroRestore

Start with the [midway summary](MIDWAY_SUMMARY.md) for the two components, architecture, inputs/outputs, metrics and current SSD data status.

A research system for **gyro → spatial blur → model-based restoration**, with independently implemented physics and an adapted published DPIR prior.

The physical component integrates calibrated rotational motion and supplies a blur operator with its exact discrete transpose. The restoration component supports HQS and proximal-gradient unfolding, plus matched image-only and gyro-conditioned controls. Ordinary weighting is the development reference; structured uncertainty is a tested mechanism whose restoration benefit remains unsupported.

**Status:** functioning and tested research foundation. The procedural demonstration exercises training and evaluation; it does not establish novelty, near-SOTA performance, or real-camera recovery. Licensed DPIR architecture/schedule adaptations are included with attribution; external datasets and pretrained weights remain outside the repository. See the [published-prior integration](docs/dpir-integration.md).

## Run

Use Python 3.11–3.13 and uv. CPU and Apple MPS float32 restoration/training are tested. Geometry/sensitivities stay explicitly on CPU, and scientific metrics use CPU float64. The lockfile pins the resolved runtime. MPS availability does not imply a speed advantage.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-research
uv sync --frozen --extra dev
uv run gyrorestore demo --output runs/first
uv run gyrorestore evaluate runs/first/model.pt --output runs/first/replay.json
```

The demo creates a checkpoint and a strict JSON report with disjoint training/evaluation seeds, training losses, per-example MSE/PSNR, configuration, environment, and source/protocol hashes. Existing run directories are never overwritten.

The separate `.venv-research` environment preserves any legacy `.venv` already in the thesis folder.

```bash
uv run gyrorestore demo --output runs/structured --uncertainty structured
uv run gyrorestore demo --output runs/diagonal --uncertainty diagonal
uv run gyrorestore inspect --imu /path/to/imu_yost.csv --camera /path/to/camera_timestamps.csv
uv run gyrorestore demo --device mps --output runs/apple
uv run gyrorestore demo --epochs 16 --stop-after-epochs 4 --output runs/paused
uv run gyrorestore demo --epochs 16 --resume runs/paused/checkpoint.pt --output runs/resumed
uv run gyrorestore validate-physics --output runs/physics.json
uv run gyrorestore study --output runs/study
```

`inspect` reports capture facts. It does not infer trustworthy synchronization from host packet arrival times. Large data and generated checkpoints belong outside Git.

Training streams one pair at a time and atomically saves the optimizer, weights, completed epoch, deterministic sampler configuration and CPU RNG state after each epoch. Resume requires matching code and configuration; a device change is allowed. CPU resume is exact. The `study` command has a fixed small procedural workload and records every candidate, operator calls, convergence and pilot/gyro diagnostics. It cannot establish benchmark quality.

```bash
uv run gyrorestore intake --root /path/to/capture --output runs/manifest.json
# Supply independently established calibration and group/license evidence when available:
uv run gyrorestore intake --root /path/to/capture --calibration calibration.json --identity identity.json --output runs/calibrated.json
uv run gyrorestore restore --root /path/to/capture --manifest runs/calibrated.json --frame-id 7 --method tikhonov --strength 10 --output runs/frame7
# A procedural checkpoint can exercise deployment; it is not a validated real-camera model:
uv run gyrorestore restore --root /path/to/capture --manifest runs/calibrated.json --frame-id 7 --method learned --checkpoint runs/first/model.pt --output runs/frame7-learned
```

`restore` checks file hashes and calibration eligibility, then saves an unclipped float32 TIFF, linear byte preview, fixed mask and diagnostics. It refuses unknown calibration. Real structured-uncertainty deployment additionally needs calibrated parameter covariance and is currently refused. See [data and benchmark contracts](docs/data-and-benchmarks.md) for limitations.

## Validate

```bash
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest --cov=gyrorestore --cov-report=term-missing
uv run python -m build
```

Tests cover analytic motion, independent scalar interpolation matrices, the exact adjoint, parameter derivatives, dense covariance/solver comparisons, invalid inputs, learning, replay, and the CLI. Every production module has a dedicated test module and a purpose recorded in [the code map](docs/code-map.md). CI enforces lint, formatting, tests, 100% statement/branch coverage, and packaging.

## Research contract

- [Validation protocol recorded before implementation](protocols/001-foundation.md)
- [Geometry, interfaces, and numerical limitations](docs/design.md)
- [Implementation justification and dedicated tests](docs/code-map.md)
- [Third-party reuse and license status](docs/licensing.md)
- [Research roadmap and claim boundaries](docs/roadmap.md)
- [Implementation audit and unresolved gaps](docs/audit-2026-09-13.md)
- [Six acquisition regimes and benchmark protocol](protocols/002-data-and-benchmarks.md)
- [Executed checks and honest development results](docs/verification.md)
- [Protocol 002 execution, amendments and remaining gates](docs/execution-2026-09-13.md)
- [Checksummed six-regime registry](configs/data-registry.json)
- [External asset eligibility ledger](configs/external-assets.json)

The default method starts from the observed image. GyroDeblurNet remains an optional external baseline or initializer after its reuse terms are resolved. The original background materials, legacy implementation, and private project plan remain local and are excluded from Git.

This repository currently reserves rights in its original code. Select a distribution license before an open-source release; dependency licenses remain separate.
