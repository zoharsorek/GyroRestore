# Design and conventions

## Interface

Images use `C × H × W`, one exposure per operator, float32 or float64, with matching dtype/device. Physical intensities are linear and PSNR uses a fixed unit range. RGB is supported by the operator and configurable model channels; the procedural experiment uses one channel.

`exposure_homographies` returns reference-image sampling transforms and trapezoidal weights. It uses body rates in rad/s and seconds on an explicitly common clock. `camera_from_imu` maps IMU vectors into the camera. Nuisance order is `[offset_s, bias_x, bias_y, bias_z, rotation_x, rotation_y, rotation_z]`.

`MotionBlur` gathers bilinear samples with zero extension. Its default observation mask keeps pixels supported throughout the exposure. `adjoint` scatters identical weights, including the observation mask. An explicit mask fixes support across calibration perturbations. It is the caller's responsibility to choose a support valid for the modeled uncertainty range.

`LowRankNoise` represents `C = D + U Uᵀ`. Woodbury solves and the determinant lemma operate on valid observations only. `parameter_modes` obtains `J L` from calibrated covariance by automatic directional derivatives; it returns detached modes. The diagonal control preserves marginal variances while discarding correlations.

The raw observed image retains all camera pixels for initialization and prior conditioning. The fixed support masks the likelihood and metrics, not the image fed to the network. Erasing those boundary pixels creates an avoidable inverse-problem boundary artifact; a constant-image regression test protects this distinction.

The initial HQS penalty is an explicit experiment setting. For the demonstration's sensor variance of 1e-4, the default penalty is 1e4. A development run with a penalty of 100 amplified noise and worsened reconstruction despite decreasing training loss. The default was selected using development images; these images must not later be called an untouched confirmatory holdout.

`UnrolledRestorer` starts from the observation. A shared residual CNN consumes the current image, observation, scaled physical backprojection, and blur magnitude. HQS then solves `(Hᵀ C⁻¹ H + beta I)x = Hᵀ C⁻¹ y + beta prior`. Proximal-gradient takes a scaled data-gradient step before the common prior. Image-only and gyro-conditioned controls omit the solve, with identical allocated prior capacity. Softplus keeps beta positive but does not certify a safe gradient-step Lipschitz bound. The residual head starts at zero. Optional per-stage output records beta, iterations, residuals and convergence. Covariance stays fixed per call; pilot-quality experiments are explicitly controlled diagnostics.

## Numerical choices

- Subtract integer clock origins before converting to floating point. No host-arrival synchronization heuristic is applied.
- Integrate each measured interval, rather than assuming exactly 2 kHz. Linearly interpolate rates for exposure endpoints; use an SO(3) exponential per interval.
- The SO(3) exponential uses Rodrigues coefficients with a small-angle polynomial branch. An analytic test exposed roughly 2e-10 error in the available library's general matrix exponential at a small angle; the specialized formula retains the stricter test tolerance.
- Center trajectories before computing their second moment. Otherwise float32 subtraction at large image coordinates can erase subpixel blur.
- Stream interpolation stencils per pose. Autograd can still retain intermediate activations during training, so streaming is not a guarantee of low training memory.
- CG differentiates through the executed iterations. `CGResult` reports actual final residual and convergence; the learned model uses a bounded approximate solve. No theorem is claimed for the learned iteration.

## Current boundaries

CPU and MPS float32 forward/backward/optimizer paths are validated on defined fixtures, including portable checkpoints and PSNR parity. Scientific metrics run explicitly in CPU float64; geometry and sensitivity construction stay on CPU. Rank-zero covariance skips the small factorization; nonzero rank uses native triangular solves with gradients. Global MPS fallback is refused. This is not CUDA validation or a full-resolution training guarantee. The operator favors correctness over a fused implementation; full learned tiling and training-memory planning remain separate work.

Only rotational static-scene/global-shutter blur is modeled. Intrinsics, extrinsics, timestamps, exposure semantics, linear radiometry, and noise calibration are supplied, not estimated by this first implementation. The existing capture may be inspected but is not automatically declared calibrated or paired.

The procedural renderer evaluates continuous textures under analytic rotation with denser integration. This is independent of the discrete gather operator and introduces modest interpolation mismatch, but is much simpler than real scenes. Its uncertainty test models a constant gyro bias along one axis; the general covariance API supports additional calibrated nuisance directions.

The original learned prior is deliberately small and independently written. Protocol 003 additionally integrates published DRUNet weights through DPIR's schedule and a spatial CG data solve; see [its declared differences and evidence](dpir-integration.md). Neither the original demo nor the pretrained integration fixture establishes leaderboard quality, statistical superiority, real-camera restoration or novelty.
