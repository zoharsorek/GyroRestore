# Experiment protocols

Protocols specify acceptance before implementation or training. Keep their numbered paths
stable. Amend a frozen rule with a dated explanation; preserve the original outcome.

| Protocol | Scope |
|---|---|
| [001](001-foundation.md) | Independent physics and learning foundation |
| [002](002-data-and-benchmarks.md) | Dataset grouping, calibration, baselines and benchmark gates |
| [003](003-published-prior.md) | Published DPIR prior integration |
| [004](004-published-baselines.md) | Previous-work reproduction and comparison rules |
| [005](005-gyrodeblurnet-integration.md) | Original gyro generator and RGB network integration |
| [006](006-real-capture-smoke.md) | Explicitly provisional real-camera smoke |
| [007](007-ircnn-parameter-learning.md) | IRCNN parity and eight-penalty MPS pilot |
| [008](008-full-image-benchmark.md) | Full-image benchmark and spatial-versus-uniform controls |
| [009](009-solver-diagnosis.md) | Independent convergence diagnosis |
| [010](010-physical-input-controls.md) | Physical-input audit and shuffled control |
| [011](011-training-data-development.md) | Frozen training intake and controlled development gates |
| [012](012-natural-image-feasibility.md) | Four-image matched, gyro and timing feasibility |
| [013](013-degradation-feasibility.md) | Two-image temporal, noise, saturation and moving-overlay feasibility |
| [014](014-uncertainty-comparison-respecification.md) | Re-specified fixture configuration and sample sizes for the uncertainty comparison |
| [015](015-gyro-anchored-correction.md) | Session calibration + per-frame planar translation, identifiability, oracle gate |
| [016](016-learned-h-recipe-poc.md) | DRAFT: learned H-recipe network (IMU tokenizer + 1-D conv), proof of concept on existing data, GPU requirements |
| [017](017-real-capture-with-reference.md) | DRAFT: real capture with a sharp reference and gyro; rig calibration and pair acceptance |
| [018](018-trained-unrolled-gyro-solver.md) | FROZEN: trained unrolled gyro solver (M0 + fine-tuned DRUNet + context MLP for per-stage ρ, σ); real-world rules and artefact guard |

See the [progress record](../docs/PROGRESS.md) for outcomes and [reports](../reports/README.md) for raw evidence.
