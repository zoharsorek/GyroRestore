# Design and conventions

## Interfaces

- Images are `C × H × W`, float32 or float64, with matching dtype and device, holding
  **linear** intensities. PSNR uses a fixed unit range. GyroBlur-Synth PNGs are stored linear
  (RSBlur convention); CRF-encoded real frames must be linearised before H.
- `geometry.exposure_homographies(times, gyro, K, start, end, samples, camera_from_imu,
  nuisance)`:
  - takes body rates in rad/s and seconds on one explicit clock;
  - `camera_from_imu` maps IMU vectors into camera axes (x right, y down, z optical);
  - the nuisance order is `[offset_s, bias_x, bias_y, bias_z, rotation_x, rotation_y,
    rotation_z]`;
  - it returns reference-image sampling homographies (midpoint reference) and normalised
    trapezoid weights.
- `geometry.pose_count` sizes the number of samples from the same inputs, at the
  95th-percentile pixel path and 2 px spacing (odd, at least 9).
- `MotionBlur` gathers bilinear samples with zero extension. Its default mask keeps pixels
  supported for the whole exposure. `adjoint` is the exact scatter transpose, including the
  mask. An explicit mask fixes support across calibration perturbations.
- `LowRankNoise` represents `C = D + U Uᵀ` on valid observations. `parameter_modes` gives
  `J L` from a calibration covariance by directional derivatives; the diagonal control keeps
  marginal variances only.

## Numerical choices

- Subtract integer clock origins before converting to floating point.
- Integrate each measured interval rather than assuming a nominal rate. Rates are linear
  between samples, with an SO(3) Rodrigues exponential per interval (small-angle polynomial
  branch).
- Centre trajectories before computing second moments, so float32 at large coordinates keeps
  sub-pixel blur.
- CG reports its actual residual and convergence. Non-converged solves stay visible and are
  never silently accepted.
- Geometry and scientific metrics run in CPU float64. Operators and priors may run in float32
  on MPS. Global MPS fallback is refused.

## Boundaries

The model covers rotational, static-scene, global-shutter blur with a box exposure profile
and a pinhole camera. Translation, rolling shutter, lens distortion and optics blur are not
modelled. Calibration is supplied or fitted, never assumed correct for real data. See
[the progress record](PROGRESS.md) for the evidence and the planned extensions.
