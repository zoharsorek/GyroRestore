# Evidence index

JSON records retain the settings and outcomes of their original runs. Historical results
are not rerun or rewritten during repository cleanup. A report is not a benchmark claim
unless its dataset coverage, calibration and evaluation protocol support that claim.

| Experiment | Records |
|---|---|
| Full-image benchmark intake and first-case profile | [Acquisition](protocol008-acquisition.json), [profile](protocol008-full-image-profile.json), [original network](protocol008-original-first-case.json) |
| IRCNN numerical parity | [Protocol 007 parity](protocol007-ircnn-parity.json) |
| Eight-penalty MPS training | [Learning and selection](protocol007-learning.json) |
| Matched-mask IRCNN/DPIR/gyro controls | [Controls](protocol007-controls.json) |
| IRCNN real transfer | [Fixed](protocol007-real-fixed.json), [learned](protocol007-real-learned.json) |
| Software checks at pilot completion | [Validation](protocol007-software-validation.json) |
| Original GyroDeblurNet integration | [Parity](gyrodeblurnet-integration.json), [one-image smoke](gyrodeblurnet-official-smoke.json), [DPIR bridge](gyrodeblurnet-dpir-bridge.json) |
| Initial DPIR real smoke | [Capture 120113](capture120113-smoke.json) |
| Other dataset intake | [Capture 123513 snapshot](capture123513-intake-snapshot.json) |
| Pose-density spacing selection, 30 training cases | [Selection](spacing-selection.json), [floor-coupling support](density-floor-coupling.json) |

The remaining `foundation-*`, `protocol002-*`, `protocol003-*`, `protocol004-*`,
`protocol005-*`, and audit files are historical development evidence. Consult the
[documentation index](../docs/README.md) for their explanatory reports.

Protocol008 available54 reports are an availability-selected subset, not the full benchmark.
Protocol009 reports diagnose development convergence without selecting image quality.

The spacing selection chose 4.0 px/sample, 16.9 mean poses, under a rule committed
before the run: all three candidate SSIM intervals overlapped, so the rule took the
cheapest. **The choice is conditional on sigma=0.01**, which is measured to understate
forward-model error, and that mis-specification penalises the denser arms specifically,
so it biases toward coarser. Re-select at the re-derived sigma before treating 4.0 px
as settled. The floor-coupling report is exploratory support that returned UNDETECTED
and cannot decide this either way; it is underpowered at any n worth running.

Protocol010 separates forward-model discrepancy on 54 availability-selected cases from
restoration quality on one inspected full-resolution case. Its mask differs from older
profiles; use its bundled common-mask baseline scores for comparison.

Protocol011 preserves the original partial inventory and the later
[complete 64-case inventory](protocol011-training-intake-complete.json). The pilot is not
the full training corpus or an independent validation split.

The [completion report](../docs/completed-validation-stage.md) interprets the later evidence:

- Protocol008 full640 manifest, public source IDs, original-network scores and CMF audit.
- Protocol012 selection, matched acceptance gate and complete gyro/timing feasibility.
- Protocol013 degradation feasibility, acquisition completion and software validation.
- Protocol014 re-specified uncertainty comparison: [result and interpretation](protocol014-uncertainty-comparison.json), [400 paired scores](protocol014-scores.jsonl).

These diagnostic samples were fixed before restoration scores. No confidence intervals,
new training, or near-SOTA claim follows from these small controlled experiments.
