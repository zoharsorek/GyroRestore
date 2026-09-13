# Protocol 001: independently implemented foundation

Recorded 2026-09-12 before implementation. This is a development protocol, not a confirmatory benchmark or a claim of research performance.

## Scope

Implement camera–gyro ingestion, rotational exposure geometry, a discrete spatially varying blur operator with its exact transpose, structured observation uncertainty, and learned model-based restoration. Use independently written code and procedural synthetic fixtures. Do not import code, data, or weights whose reuse terms are unresolved.

The main restoration method starts from the observed image. External-network initialization is optional, subject to licensing, and is not a dependency. Real calibration estimation, translational blur, rolling shutter, public benchmark reproduction, and near-SOTA claims require subsequent evidence.

## Conventions fixed before code

- Images are floating-point channel × height × width tensors in a linear intensity domain. Integer pixel coordinates refer to pixel centers; x points right, y down, z forward.
- Angular velocities are right-handed body rates in radians/second. Camera-from-IMU rotation maps IMU vectors into camera coordinates. The reference pose is the exposure midpoint.
- Camera-to-world rotations satisfy R_next = R_current exp([omega] dt). Projection samples the reference image at K R_reference^T R_exposure K^-1 p.
- Use trapezoidal exposure weights and bilinear sampling with zero extension. Mask observations outside common valid support. The transpose scatters the exact same interpolation weights; it is not an inverse warp.
- Preserve integer hardware timestamps. Clock origin, scale, and timestamp event semantics are explicit inputs, never inferred from host packet arrival.
- Nuisance parameters are time offset (seconds), gyro bias (rad/s, three axes), and extrinsic rotation correction (radians, three axes). Small-error Jacobians yield C = D + U U^T on a fixed observation mask.
- Covariance is frozen within each restoration data step. This is a surrogate quadratic update; no convergence theorem or exact marginal-MAP claim is implied.

## Acceptance tests

| Behavior | Independent evidence required |
| --- | --- |
| Raw ingestion | Handwritten valid/malformed fixtures; preservation of large integer timestamps; batched host timestamps do not alter sensor times. |
| Geometry | Analytic constant-axis rotation; midpoint identity; irregular sampling; invalid calibration and uncovered exposure rejected. |
| Blur and transpose | Identity/linearity, analytic integer and fractional translation, independent scalar dense-matrix oracle, float64 inner-product error <1e-9, float32 <1e-5. |
| Differentiability | Autograd gradcheck and finite differences away from interpolation knots for images, rates, and nuisance parameters. |
| Covariance | Dense inverse/log-determinant comparison, zero-uncertainty limit, diagonal control, correlated modes, masks, and invalid noise/covariance rejection. |
| Data solve | Compare to a dense SPD solution, including zero RHS, convergence and iteration limits. |
| Learned solver | Physical fixed point, parameter gradients, deterministic replay, sensitivity to operator changes, and loss reduction on a separate tiny training fixture. |
| Experiment interface | End-to-end train/evaluate/checkpoint round trip, disjoint deterministic seeds, strict finite JSON report, no output overwrite by default. |
| Packaging | Lint, all dedicated tests, coverage, wheel build, and installed CLI smoke test. |

Every production module must have a dedicated test module and a row explaining its purpose in `docs/code-map.md`. Coverage supports this requirement but does not replace meaningful numerical references. Public final-test data is not used during development.

## Development demonstration

Use procedural images and analytically specified camera rotations. Reserve disjoint seeds for training and evaluation. Save configuration, source/protocol hashes, environment, model checkpoint, per-example errors, and run status. Synthetic demonstration scores establish that the path executes and learns; they do not validate real camera calibration, statistical superiority, or novelty.

## Later research gates

Before benchmark training, freeze a separate dataset/split/budget protocol using the parent project plan. Before confirmatory evaluation, freeze the final model and statistical analysis. Required real-world evidence remains independent exposure synchronization, calibration, and accepted sharp references.
