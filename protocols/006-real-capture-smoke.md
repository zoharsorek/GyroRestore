# Protocol 006 — real capture execution smoke

Specified before execution, 13 September 2026. This answers whether the actual
capture_20251215_120113 can pass through the published motion generator and spatial
DPIR pipeline while physical calibration remains unresolved.

- Fixed selection: frame 1, native-resolution central 256×256 crop, no search for a
  favorable frame or crop. Preserve source TIFF/CSV bytes and existing eligibility manifest.
- Read original Yost device ticks and rates. Assume ticks are microseconds; anchor
  the first device sample to its first logged host arrival. Anchor camera hardware
  time to the first logged camera host time and assume the hardware event starts
  exposure. These are provisional offsets, not validated synchronization. Refuse
  extrapolation and device-time gaps above 5 ms in the exposure window.
- Assume 8 mm focal length / 3.45 µm pitch, centered principal point, identity
  camera-from-IMU axes, zero gyro bias, no distortion, global shutter. Use Mono16
  scaling 0..65535 and a fixed noise sigma of 2/255. These are declared smoke
  assumptions; do not fit them using this image or relabel them as calibration.
- Use original GyroDeblurNet gyro embedding with the documented 11-point exposure
  adapter and inverse-pose physical bridge. Use released grayscale DRUNet in eight
  DPIR stages, CG limit 100 and relative tolerance 1e-5. Native MPS, no global fallback.
- Acceptance: hashes match the pre-run files, the exposure is bracketed, CMF and
  output are finite, nonempty fixed valid mask, unchanged output dimensions, all
  eight solves converge, and relative forward/adjoint dot-product discrepancy ≤1e-5.
  Numerical failure must remain visible. No tuning/reselection to rescue a failure.
- Report timing, retained area, predicted blur magnitude, input/output ranges,
  per-stage convergence and reblur RMSE before/after on the same mask. Reblur RMSE
  is a model-consistency diagnostic, not evidence of sharp-image recovery.
- Save raw crop, float restored TIFF, CMF, poses, mask, and a side-by-side preview
  with identical fixed display mapping. No PSNR, SSIM or LPIPS without an accepted
  sharp reference. Do not change the main manifest's calibration_unknown status.
