# Protocol 005 — GyroDeblurNet integration acceptance

Recorded before implementation, 13 September 2026. Primary reference is the official
CVPR 2025 release, `ff8beec5d0af6e8e132bbff1db19ce46247ce869`.

1. Preserve upstream model, architecture utilities, field generator and evaluation
   scripts byte-for-byte. Store per-file SHA256 and origin. Keep dataset/checkpoint
   files external. Test copied-file integrity; distinguish first-party coverage from
   untouched upstream code. Preserve all embedded copyright notices.
2. Make only a documented runtime adapter for the generator's missing starting index,
   camera intrinsics, pixel grid and input arrays. Execute its existing field-generation
   function, not a newly written approximation. Test canonical 11-sample input against
   separately executed upstream code (max absolute CMF difference ≤1e-5 px).
3. For arbitrary exposure/IMU rates, explicitly resample a bracketed calibrated interval
   to 11 points using piecewise linear interpolation, matching the released generator's
   linear interpolation path. This is an adapter, not the paper's described cubic-spline
   scheme. Reject gaps, extrapolation, malformed calibration and nonfinite outputs.
4. Return the original 16-channel field (vectors in image pixels, half-resolution grid)
   and the nine midpoint-referenced homographies used to construct it. Verify zero motion,
   constant rotation, changing/reversing motion and crop-coordinate equivalence against
   independent analytic references. Reconstruct cumulative paths from CMF channels and
   compare to the retained homographies. Do not derive physical PSFs from learned features.
5. Bridge the retained homographies to the existing forward/adjoint operator with declared
   trapezoidal exposure weights; verify identity, independent dense rendering and adjoint
   agreement. This quadrature bridge is our interface, not an original-network component.
6. Load the released checkpoint strictly and run the unmodified network on CPU using
   torchvision's native deformable convolution. Compare to direct original-code inference
   on fixed RGB/CMF fixtures at max absolute error ≤1e-6. Check sensitivity to nonzero gyro.
   MPS is enabled only if its actual deformable operator passes, never via global fallback.
7. Provide repeatable CLI field generation, pretrained prediction and dataset scoring.
   Official scoring uses RGB bytes after clip/multiply/truncate, PSNR/SSIM, fixed IDs and
   retained failures. A 640-case benchmark claim requires the actual official test set;
   tiny fixtures and existing real images do not establish it.
8. First-party adapters require dedicated tests, pinned environment, source/checkpoint
   hashes, frozen experiment configs, example commands and machine-readable result records.
   Reorganize the public entry documentation around the baseline pipeline, reproduction
   instructions, data requirements, known limitations and attribution. Archive prior
   prototype work as controls; do not erase historical negative results.

The full GyroDeblurNet is an end-to-end competitor. The thesis model-based branch uses
its physical motion construction with a separately named non-blind solver. Neither a
pretrained smoke run nor code coverage constitutes SOTA or real-camera validation.
