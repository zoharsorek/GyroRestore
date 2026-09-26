# Evidence index

JSON records keep the settings and outcomes of their original runs; they are never
rewritten, except for clearly labelled supplementary readings. What each one establishes,
and its limits, is stated in the [progress record](../docs/PROGRESS.md).

| Topic | Records |
|---|---|
| GyroDeblurNet reproduction, 640 test images | `protocol008-full640-{reproduction-gate,original,manifest,source-ids,binding,cmf-audit}.json`, `protocol008-full640-scores.jsonl` |
| DPIR integration equivalence | `protocol003-dpir.json` |
| Learned-penalty pilot (negative) | `protocol007-learning.json`, `protocol007-controls.json` |
| CG budget evidence | `protocol009-first-stage.json`, `protocol009-full-image-cap300.json` |
| 64-case training intake | `protocol011-training-intake-complete.json` |
| Timing and gyro tolerance | `protocol012-natural-feasibility.json`, `protocol012-matched-gate.json` |
| Structured uncertainty M3 (negative) | `protocol014-uncertainty-comparison.json`, `protocol014-scores.jsonl` |
| Released field vs gyro H (test split, forward only) | `operator-provenance.json` |
| H error budget and regime headroom | `error-budget.json`, `regime-headroom.json` |
| Rebuilt H | `path-alignment.json`, `forward-ablation.json`, `zero-shot-count.json`, `sigma-noisy.json`, `h-restoration-check.json`, `blind-axes.json`, `cg-cap-check.json` |
| Drone bonus | `axis-timing-gate/run4-{all,filtered}.json`, `capture120113-smoke.json`, `capture123513-intake-snapshot.json` |
| Licensing and reuse evidence | `gyrodeblurnet-official-smoke.json`, `gyrodeblurnet-integration.json`, `protocol007-ircnn-parity.json` |
