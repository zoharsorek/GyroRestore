# Documentation

Start with [setup](getting-started.md), [workflow examples](../examples/README.md), and
[current results](results.md). The README and these pages describe the current supported state.

## Current implementation

| Topic | Guide |
|---|---|
| Component 1: original gyro motion generator and physical interface | [GyroDeblurNet integration](gyrodeblurnet-integration.md) |
| Component 2: frozen IRCNN and eight learned penalties | [IRCNN experiment](ircnn-parameter-learning.md) |
| Published DPIR comparison | [DPIR integration](dpir-integration.md) |
| Raw camera deployment and provisional assumptions | [Real-capture smoke](real-capture-smoke.md) |
| Module responsibilities and dedicated tests | [Code map](code-map.md) |
| Asset rights and exact revisions | [Licensing and provenance](licensing.md) |

## Research and validation

- [Completed validation stage](completed-validation-stage.md): full test release, original-network evaluation and controlled natural-image diagnostics.
- [Reproduce natural-image diagnostics](../examples/natural-feasibility.md).

- [Full-image benchmark execution](full-image-benchmark.md): current acquisition, physical-interface checks and first full-resolution controls.

- [Current roadmap](roadmap.md): completed work and next acceptance gates.
- [Paired-data strategy](paired-to-real-strategy.md): training versus unpaired deployment.
- [Data and benchmark contracts](data-and-benchmarks.md): properties, grouping and comparisons.
- [Protocols](../protocols/README.md): prospective rules for each experiment.
- [Report index](../reports/README.md): machine-readable evidence, including negative results.

## Historical records

These records preserve decisions and measurements at their original stage. They are not
alternative descriptions of the current implementation. Follow the current pages above
when setting up a new run.

- [Foundation design](design.md), [foundation verification](verification.md).
- [Initial audit](audit-2026-09-13.md), [Protocol 002 execution](execution-2026-09-13.md).
- [Prior-work correction](prior-work-first.md), [published-baseline planning](published-baseline-iteration.md).
- [Component 2 selection rationale](component2-selection.md).
- [Historical midway summary](../MIDWAY_SUMMARY.md).

Existing paths are retained so citations and experiment records continue to resolve.

[Repository stabilization record](repository-maintenance.md) documents the directory move and checks.

- [Benchmark continuation and solver diagnosis](solver-diagnosis.md)

- [Physical-input audit and shuffled control](physical-input-audit.md)

- [GyroBlur-Synth training intake](training-data-intake.md)
