# Research milestones

The latest direction is [published-baseline iteration](published-baseline-iteration.md),
governed by [Protocol 004](../protocols/004-published-baselines.md): measure published
components before research modifications. DeepGyro's core functions have now been
evaluated; suitability is conditional on its line-motion approximation. Venue policy
for WACV/TPAMI versus CVPR/ICCV/ECCV is awaiting clarification.

The user's clarified priority is to improve existing work in both components. The [prior-work-first correction](prior-work-first.md) now governs the immediate sequence: establish DeepGyro preprocessing as a reference, reproduce published non-blind restoration (DPIR first), then test isolated adaptations. The compact custom prototype remains infrastructure and a development control.

The [implementation audit](audit-2026-09-13.md) and [Protocol 002](../protocols/002-data-and-benchmarks.md) define the operative next-stage sequence, all six local exposure regimes, and baseline/benchmark acceptance gates.

The implementation follows the user's clarified scope: independently implement gyro-to-blur physics and our own model-based deblurring method. External restoration networks are optional comparisons after license clarification.

Protocol 002 execution has added raw intake/calibration contracts, crop/resize/orientation geometry, deterministic baselines, benchmark conventions, grouped analysis, streaming resume, MPS support, per-stage diagnostics and a bounded HQS/proximal-gradient/control study. The [execution record](execution-2026-09-13.md) distinguishes completed software/simulation work from the still-missing hardware and external-benchmark evidence. A mechanism passing its numerical test does not establish a useful research contribution.

1. **Executable foundation:** explicit clocks, geometry, exact adjoint, structured covariance, differentiable solves, learned prior, procedural training/evaluation, dedicated tests, packaging, and CI.
2. **Calibrated real pipeline:** confirm sensor tick units and camera timestamp event, estimate intrinsic/extrinsic/clock/noise uncertainty using independent captures, add a calibration manifest and accepted image adapter. Preserve raw data and exclusion reasons.
3. **Benchmark-ready model:** clear dataset/baseline rights, lock splits and search budgets, reproduce the eligible baseline, profile full-resolution memory/runtime, screen stronger priors and 3/6-stage configurations under matched budgets.
4. **Scientific contribution:** test structured uncertainty against ordinary weighting, identical-marginal diagonal covariance, learned confidence, and bounded calibration refinement. Establish covariance calibration and where linearization fails. Include wrong/absent/oracle-gyro controls.
5. **Confirmatory evaluation:** lock checkpoints, evaluation rules, perturbations, and independent groups. Report near-SOTA noninferiority only on a named eligible benchmark, and real-camera recovery only with independent accepted sharp references.

The broad research plan remains in the local thesis folder. This repository's first protocol validates infrastructure and an executable learning path; it does not claim that milestones 2–5 are complete.
