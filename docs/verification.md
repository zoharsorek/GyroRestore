# Foundation verification — 2026-09-13

This is the historical foundation report. Current evidence is in [Protocol 003's DPIR integration](dpir-integration.md) and [Protocol 002's execution record](execution-2026-09-13.md). Historical source hashes and metrics below are preserved.

Production source revision: `8e1fe31` (the following documentation/report commit does not change implementation).

## Software evidence

- 136 tests passed, including all dedicated production-module suites and distribution-content checks.
- Statement and branch coverage: 100%; the repository enforces that threshold.
- Lint and formatting passed; the source distribution and wheel built successfully.
- A fresh environment installed from `uv.lock`; the full suite also passed in that environment.
- The installed CLI read the supplied acquisition successfully: 681 camera frames and 271,037 IMU records. It reported unverified synchronization rather than inventing an alignment.
- CI is configured for Python 3.11/3.12/3.13 on Linux CPU. The private `zoharsorek/thesis` remote now exists, but code upload and remote CI await matching GitHub CLI authorization. The browser still showed an empty remote during the 13 September audit.

## Procedural development results

Identical training budget: 16 procedural training images, 16 epochs, four disjoint development-evaluation seeds, 24 × 24 pixels, one channel, two HQS stages, width 12, six CG iterations per stage, initial penalty 10,000, seed 0. The observation renderer is independent of the discrete inference operator. These evaluation seeds were inspected during development and are not an untouched confirmatory holdout.

| Method | Mean per-image PSNR (dB) |
| --- | ---: |
| Observed input | 37.7455 |
| Ordinary noise weighting | 43.7083 |
| Diagonal calibration uncertainty | 43.2658 |
| Structured calibration uncertainty | 38.2232 |

The basic model improves every development example. Structured uncertainty does not outperform the simpler models in this demonstration. This result does not establish a novel contribution or justify selecting structured uncertainty as the final method. The small prior and procedural data do not establish near-SOTA quality or real-camera recovery.

Exact configurations, source/protocol hashes, training curves, and per-example metrics are in `reports/foundation-{none,diagonal,structured}.json`. Model checkpoints remain local in ignored run folders. Reproduce from source revision `8e1fe31` with `gyrorestore demo --output <new-directory> --uncertainty <mode>` and its default configuration. Current streaming/sampler changes define a new experiment and cannot be used to promise the historical numbers.

## Problems caught and corrected

1. A small-angle precision discrepancy in the available general matrix exponential: replaced with a tested Rodrigues formulation.
2. Cancellation when computing small blur magnitudes at large pixel coordinates: center trajectories before squaring.
3. Removing useful boundary observations from the prior: keep the input image intact and mask only the physical likelihood/metrics.
4. An overly weak prior penalty for the synthetic noise scale: expose and record the penalty in the experiment configuration. Early development runs performed worse than the input and were not used as evidence of restoration success.

Real calibration, a licensed benchmark, stronger-prior screening, independent physical tests, and confirmatory statistics remain subsequent research milestones.

The [13 September audit](audit-2026-09-13.md) reran all 136 tests, confirmed the report/source hashes, and defines the remaining gaps. Follow [Protocol 002](../protocols/002-data-and-benchmarks.md) for further data and benchmark work.
