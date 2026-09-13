# GyroRestore

An independently implemented research system for **gyro → spatial blur → model-based restoration**.

The physical component integrates calibrated rotational motion and supplies a blur operator with its exact discrete transpose. The restoration component alternates a small learned image prior with explicit HQS data solves. A low-rank uncertainty model represents shared calibration errors; a diagonal variant provides a controlled comparison.

**Status:** functioning and tested research foundation. The procedural demonstration exercises training and evaluation; it does not establish novelty, near-SOTA performance, or real-camera recovery. No third-party restoration code, dataset, or pretrained weights are included.

## Run

Use Python 3.11–3.13 and uv. CPU execution is the validated starting point. The committed lockfile pins transitive dependencies as well as the tested runtime.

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
```

`inspect` reports capture facts. It does not infer trustworthy synchronization from host packet arrival times. Large data and generated checkpoints belong outside Git.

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

The default method starts from the observed image. GyroDeblurNet remains an optional external baseline or initializer after its reuse terms are resolved. The original background materials, legacy implementation, and private project plan remain local and are excluded from Git.

This repository currently reserves rights in its original code. Select a distribution license before an open-source release; dependency licenses remain separate.
