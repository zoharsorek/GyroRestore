# Research milestones

The [implementation audit](audit-2026-09-13.md) and [Protocol 002](../protocols/002-data-and-benchmarks.md) define the operative next-stage sequence, all six local exposure regimes, and baseline/benchmark acceptance gates.

The implementation follows the user's clarified scope: independently implement gyro-to-blur physics and our own model-based deblurring method. External restoration networks are optional comparisons after license clarification.

1. **Executable foundation:** explicit clocks, geometry, exact adjoint, structured covariance, differentiable solves, learned prior, procedural training/evaluation, dedicated tests, packaging, and CI.
2. **Calibrated real pipeline:** confirm sensor tick units and camera timestamp event, estimate intrinsic/extrinsic/clock/noise uncertainty using independent captures, add a calibration manifest and accepted image adapter. Preserve raw data and exclusion reasons.
3. **Benchmark-ready model:** clear dataset/baseline rights, lock splits and search budgets, reproduce the eligible baseline, profile full-resolution memory/runtime, screen stronger priors and 3/6-stage configurations under matched budgets.
4. **Scientific contribution:** test structured uncertainty against ordinary weighting, identical-marginal diagonal covariance, learned confidence, and bounded calibration refinement. Establish covariance calibration and where linearization fails. Include wrong/absent/oracle-gyro controls.
5. **Confirmatory evaluation:** lock checkpoints, evaluation rules, perturbations, and independent groups. Report near-SOTA noninferiority only on a named eligible benchmark, and real-camera recovery only with independent accepted sharp references.

The broad research plan remains in the local thesis folder. This repository's first protocol validates infrastructure and an executable learning path; it does not claim that milestones 2–5 are complete.
