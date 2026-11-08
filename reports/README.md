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

§56 original-chain PMA experiment: [mechanics preregistration](s56-preregistration.json)
and [fixed four-arm pilot plan](s56-pilot-plan.json). These concern descriptive
and operator-reweighting PMAs around the one-stage CG/DRUNet chain, independently
of the native GDN experiments in §§52–55.
The [retained §56 result](s56-dual-pma.json) includes every arm, negative outcomes,
endpoint removals and checkpoint verification. [Original-chain MPS parity](s56-legacy-parity.json)
checks the zero-PMA wrapper separately from any quality claim.

§57 [filter-sweep scope](s57-filter-plan.json) and [retained results](s57-output-filters.json):
41 independent post-filter settings on the exact original20-scene real gallery,
with unchanged-source verification and an offline visual comparison.

§58 [sampling plan](s58-sampling-plan.json) and
[retained sampling diagnostic](s58-sampling-results.json): two monitor crops,
spatial box quadrature versus temporal refinement, one/eight-stage DPIR,
exact transpose and convergence checks. Not the trained all-components chain.

§59 [displacement-penalty plan](s59-displacement-plan.json),
[matched pilot results](s59-displacement-results.json), and
[spatial Wiener-style inversion sweep](s59-wiener.json). The penalty reduces
operator drift but has no development PSNR gain in the 32-step pilot. The
Wiener sweep uses the full spatial operator, without pooling or learned priors;
real crops have no sharp ground truth, while synthetic controls are explicitly
matched-model sanity checks.

§60 [global histogram-PSF comparison](s60-histogram.json): version_0-style pooled
PSF, legacy versus exact pixel bins, full-frame fixed DRUNet/refiner and Wiener
outputs on two monitor scenes. Oscillatory artifacts persist without spatial
variation; no real-image PSNR or model-accuracy claim.

- `s61-ringing-operators.json`: matched strong-ringing regions, 126 converged
  solves, source hashes and qualitative findings; no real-image PSNR.

- `s62-operator-plan.json`: preregistered development pilot for directional PSD
  supervision of RecipeNet/operator PMA; accuracy checked against corrected
  trajectories and forward renders independently of the training objective.

- `s62-operator-spectrum.json` and `s62-extended-operator-spectrum.json`: retained
  32/512-update comparisons, direct operator metrics and frozen-chain PSNR.

- `s63-operator-plan.json` / `s63-operator-spectrum.json`: exact-render target
  control with unchanged network inputs and evaluation observations.
- `s63-probe-plan.json` / `s63-operator-probes.json`: paired Rademacher operator
  comparisons against corrected-reference geometry; no real-image oracle.

- `s64-direct-plan.json` / `s64-direct-operator.json`: per-record calibration
  fitting with RecipeNet bypassed, corrected-reference operator metrics and
  frozen-chain restoration. Includes current ±3-SD and wider-pivot controls.

- `s65-strong-plan.json` / `s65-strong-blur.json`: persistent ringing controls
  using the same operator to render and restore, with/without added noise.

- `s66-forward-plan.json` / `s66-forward-pixels.json`: original stored-pair
  forward check, channel-wise residuals, quantization hypotheses and independent
  explicit image-operator matrix-row multiplication verification.

- `s67-forward-attribution-plan.json` / `s67-forward-attribution.json`: fixed
  development cases, coarse non-blind review boxes, camera sensitivities and
  exact full-frame RSBlur/fp16 observation replay. Per-channel residuals for
  all regions and ordered increments; raw tensor bundle is outside Git.
- `s67-forward-attribution-findings.json`: explicitly post-audit interpretation,
  including failed background-candidate screens, incomplete object annotations
  and objects outside crops. Does not certify static ground truth or real gains.

- `s68-fixed-h-plan.json` / `s68-fixed-h-results.json`: matched clean/noisy
  fixed-operator1/4/8-stage restoration, endpoint-controlled one-stage baseline
  plus original-start1 control. Includes per-stage PSNR/artifact proxies,
  convergence, runtime, all development gate outcomes and secondary comparisons.
  Gallery, raw solved/denoised tensors and visual review are outside Git in
  `../artifacts/fixed-h-stage-comparison-v1/`; no real-image superiority claim.
- `s68-cpu-precision-check.json`: secondary float64 first-step checks on3568/3873;
  both converge, one correction-RMS screen fails. Does not establish full CPU/MPS
  pipeline parity; primary stage-comparison data and thresholds remain unchanged.

- `s69-fixed-h-plan.json` / `s69-fixed-h-results.json`: precision-first2x2
  regularization controls on the two difficult paired synthetic examples.
  All136 CG solves converge; all regularization candidates fail at least one
  preset trade-off gate. No failed candidate is promoted.
- `s69-fixed-matrix-precision.json`: CPU float64 references using frozen MPS
  coefficients, eliminating reinterpolation as a confound; both tighter sampled
  first steps pass the0.001 RMS screen.
- `s70-real-development-plan.json` / `s70-real-development-results.json`:
  full-frame current1/8 versus historical8-stage and cached published GDN on
  the20 existing monitor scenes; no real sharp GT, PSNR or sealed benchmarking.
