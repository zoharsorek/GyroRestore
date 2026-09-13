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

The remaining `foundation-*`, `protocol002-*`, `protocol003-*`, `protocol004-*`,
`protocol005-*`, and audit files are historical development evidence. Consult the
[documentation index](../docs/README.md) for their explanatory reports.

Protocol008 available54 reports are an availability-selected subset, not the full benchmark.
Protocol009 reports diagnose development convergence without selecting image quality.

Protocol010 separates forward-model discrepancy on 54 availability-selected cases from
restoration quality on one inspected full-resolution case. Its mask differs from older
profiles; use its bundled common-mask baseline scores for comparison.

Protocol011 records a frozen 64-case training intake pilot, with missing assets retained.
It is not a completed training corpus, validation split or restoration experiment.
