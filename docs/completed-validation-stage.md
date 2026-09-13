# Completed validation stage — 14 September 2026

The public-download retry succeeded. All **640 official test triples** and all **64 frozen
training-pilot triples** are verified on the SSD. The full original-network evaluation,
640-field geometry audit and 80 controlled restorations are complete. All experiments used
full 1280×720 image geometry; quality diagnostics include fixed center/periphery regions.
The Mac remained awake through execution using `caffeinate -ims`.

![Controlled diagnostic results](assets/controlled-diagnostics.svg)

## What each component now establishes

| Part | Input → output | Evidence and limits |
|---|---|---|
| Component 1 | Raw gyro, intrinsics and exposure → nine poses; or released CMF → nine projective transforms → spatial blur operator/adjoint | Original GyroDeblurNet motion generator is reused. All 640 released fields pass the .001-pixel representation gate. Maximum residual: 0.000002127 px. This verifies representation, not true camera-motion accuracy. The learned image-conditioned refinement in the full network is not part of this physical interface. |
| Component 2 | Blurred luminance image plus spatial operator → HQS restoration with frozen IRCNN; frozen DRUNet/DPIR is a comparison | All three declared baselines pass the matched natural-image gate. No parameters were trained in this stage. The previously trained procedural schedule remains separate historical evidence. |
| Published comparator | Blurred RGB image plus released CMF → original trained GyroDeblurNet RGB output | Complete 640-image evaluation with pinned original checkpoint, original byte scoring and every ID retained. This is the published neural network, not our model-based pipeline. |

```mermaid
flowchart LR
    G[Gyro + intrinsics + exposure] --> M[Original motion generator]
    F[Released motion field] --> D[Audited projective decoding]
    M --> A[Spatial blur operator + adjoint]
    D --> A
    A --> H[HQS + frozen IRCNN or DRUNet]
    B[Blurred luminance image] --> H
    H --> R[Restored image + convergence diagnostics]
    S[Sharp reference] --> V[Full common-support PSNR / SSIM + center / periphery]
    R --> V
```

## Full published-network reproduction

| Measure | Measured | Paper target | Frozen tolerance |
|---|---:|---:|---:|
| Mean PSNR | 27.275914 dB | 27.28 dB | ±0.05 dB |
| Mean SSIM | 0.780203 | 0.7803 | ±0.001 |
| Failed inference | 0 / 640 | 0 | 0 |

**Reproduction gate: PASS.**

The frozen split contains exactly IDs 000001–000640, matching the archived public source
IDs. Each blur/reference/field checksum is frozen. No images were resized, center-cropped,
omitted or tuned. Scores use the original RGB clip/multiply/truncate-to-byte convention
and per-image averaging. The already inspected first image remains included and disclosed.
This is baseline reproduction and development evaluation, not a fresh confirmatory holdout.

Evidence: [manifest](../reports/protocol008-full640-manifest.json),
[source IDs](../reports/protocol008-full640-source-ids.json),
[original report](../reports/protocol008-full640-original.json),
[all scores](../reports/protocol008-full640-scores.jsonl),
[reproduction gate](../reports/protocol008-full640-reproduction-gate.json),
[geometry audit](../reports/protocol008-full640-cmf-audit.json).

## Controlled motion diagnosis — four images

[Protocol 012](../protocols/012-natural-image-feasibility.md) was committed before restoration.
Use fixed IDs 000001,005150,005238,005500, independent SciPy rendering, full common support,
eight solver stages and unchanged convergence tolerances. Reference, observation and noise
stay identical while only the supplied gyro/timing changes. All 60 restorations are retained.
All three methods pass the prospective matched gate: at least +1 dB mean PSNR and no mean
SSIM decrease in each of the two provisional source-family subsets, with converged solves.

| Method | Matched PSNR | Gyro .005 loss | Gyro .02 loss | Timing +1 ms loss | Timing +5 ms loss |
|---|---:|---:|---:|---:|---:|
| IRCNN fixed | 36.333 | 0.346 | 3.274 | 2.201 | 11.176 |
| IRCNN shared ×4 | 35.584 | 0.164 | 2.167 | 1.490 | 9.995 |
| DPIR | 36.302 | 0.327 | 3.251 | 2.107 | 11.068 |

All values are dB; positive loss means worse than the matched model. Failures: 0/60.

Timing is particularly consequential here: +1 ms costs about 1.5–2.2 dB on average
across the fixed priors, and +5 ms costs about 10–11 dB. This makes independent timing
validation a concrete prerequisite for interpreting learned parameter gains.

These are descriptive four-image means; the complete report also records SSIM, individual
cases, forward discrepancy and fixed image regions. A converged numerical solve can still
produce a poor restoration when its physical input is wrong. The timing/gyro severities
are diagnostic choices fixed in advance, not calibrated error distributions for our camera.

Evidence: [selection and groups](../reports/protocol012-selection.json),
[matched gate](../reports/protocol012-matched-gate.json),
[all 60 results](../reports/protocol012-natural-feasibility.json).

## Temporal, noise, saturation and moving-overlay diagnosis — two images

[Protocol 013](../protocols/013-degradation-feasibility.md) was committed before synthesis.
Fixed IRCNN, IDs 000001 and 005238, 20 restorations. Temporal tests use a fixed independently
rendered 129-pose observation and compare 9/33/129-pose inference. Other factors use the
nine-pose observation model with one specified perturbation. These are controlled synthetic
stress tests, not a reproduction of the authors' full training degradation or camera noise.

| Condition | PSNR dB | SSIM | PSNR change from paired control |
|---|---:|---:|---:|
| matched | 36.916 | 0.94975 | +0.000 dB |
| temporal_9 | 30.220 | 0.82326 | -3.012 dB |
| temporal_33 | 34.423 | 0.90281 | +1.191 dB |
| temporal_129 | 33.232 | 0.84892 | +0.000 dB |
| signal_0.0005 | 25.091 | 0.53309 | -11.826 dB |
| signal_0.002 | 16.582 | 0.28587 | -20.335 dB |
| saturation_2 | 29.432 | 0.84812 | -7.485 dB |
| saturation_4 | 16.405 | 0.63418 | -20.511 dB |
| moving_4 | 35.522 | 0.94177 | -1.395 dB |
| moving_16 | 32.877 | 0.92880 | -4.039 dB |

Failures: 0/20.

In both temporal cases, 33-pose inference outperforms 129-pose inference in PSNR and
SSIM even though the latter matches the observation renderer. Thus improving forward-model
accuracy alone is insufficient with a fixed prior and schedule. This observation does not
select 33 poses for future validation or establish a general optimum.

Temporal changes are paired against 129-pose inference on the identical dense observation;
other changes are paired against the matched Gaussian control. These controls must not be
interchanged. All rows include full support, center and periphery scores. No confidence
intervals or generalization ranking is justified by two images.

Evidence: [all 20 results](../reports/protocol013-degradation-feasibility.json),
[descriptive summary](../reports/protocol013-completion-summary.json).

## Data, reproducibility and software

- Training pilot: 64 sharp/blur/saturation-mask triples, 192 verified assets; 39,116 gyro
  samples and 14,600 index entries. All proposed eleven-sample windows are in bounds.
  The visible listing has only 5,500 images per category; full training-release coverage
  remains unresolved. [Complete inventory](../reports/protocol011-training-intake-complete.json).
- Visual review groups 60 outdoor candidates together and four indoor/gallery candidates
  together. There is no cross-family overlapping gyro window, but source-scene lineage
  remains unverified. The indoor examples used here are now inspected diagnostics, not
  untouched confirmatory validation. No exact pixel duplicates does not imply independence.
- Frozen source/input/checkpoint hashes and all failures are retained. Raw assets and weights
  stay outside Git. [Acquisition completion](../reports/protocol013-acquisition-completion.json).
- Native Apple MPS ran inference. Concurrent GPU workloads mean recorded wall times are
  execution diagnostics, not controlled speed comparisons. Isolated latency and peak MPS
  memory were not measured for these full runs; do not infer them from host RSS or paper times.
- **398 local tests passed, zero skipped, 100% first-party statement/branch coverage**,
  including published-weight checks. Dedicated tests cover the independent renderer,
  adjoint, temporal interpolation, deterministic perturbations, acceptance gates, retained
  failures and atomic downloads with bounded transient retries. Lint and formatting pass.
  [Software record](../reports/protocol013-software-validation.json).
- [Reproduction examples](../examples/natural-feasibility.md) describe the tested APIs.
  Protocols 012 and 013 were committed as `86cd0d8` and `b212b59` before their experiments;
  experiment implementation is in `92f48fa`. Download retry hardening is in `0aec936`.

## What remains and what authorizes it

This completes the frozen acquisition and feasibility stage. It does **not** complete the
thesis, validate real-camera calibration, or demonstrate near-SOTA restoration by our pipeline.

1. Resolve source-scene lineage and full training-release coverage. Freeze independent
   scene and motion groups, validation size and tuning budget before any natural-image
   parameter training. Do not repurpose these inspected diagnostic examples as a final test.
2. Use the observed mismatch sensitivities to specify one falsifiable improvement, with
   fixed severity grids, paired PSNR/SSIM, motion discrepancy and numerical acceptance.
   Physical timing/gyro uncertainty and temporal integration are candidates; no winning
   learned method is established here. Freeze the modification and comparisons prospectively.
3. Run the full 640-image physical-method/control comparison after its compute and model
   choices are frozen. Earlier profiles imply a multi-day Mac workload; the original-network
   run above does not substitute for this sweep. Keep RGB published scoring separate from
   grayscale physical-prior comparisons and preserve common support across controls.
4. Validate real-camera timing, axes, intrinsics, exposure and radiometry independently.
   The SSD captures remain deployment/smoke data without sharp-reference PSNR/SSIM.

The prior negative finding remains: the learned procedural eight-penalty schedule did not
beat shared-scalar tuning or DPIR. Neither high matched synthetic scores nor reproduction
of an existing network proves novelty or near-SOTA performance for the proposed method.
