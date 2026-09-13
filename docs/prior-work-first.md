# Prior-work-first correction — 13 September 2026

This decision supersedes the architecture-first development sequence: establish published reference implementations for both components before interpreting our prototype as an improvement. Existing numerical code and tests remain useful infrastructure, not a reproduced published method.

## Component 1: DeepGyro reference

The 15 December 2025 email explicitly cites Mustaniemi et al., *Gyroscope-Aided Motion Deblurring with Deep Networks* (WACV 2019), arXiv 1810.00986. The [official DeepGyro repository](https://github.com/jannemus/DeepGyro) supplies preprocessing from timestamped gyro, image timing/exposure and calibration. Required calibration includes intrinsics, camera–IMU rotation, temporal offset and readout time. Neither its code nor its checkpoint has been integrated or reproduced in this project.

The inspected [preprocessing implementation](https://github.com/jannemus/DeepGyro/blob/master/preprocess/utils.py) outputs two encoded displacement components from exposure endpoint rotations, with row-dependent timing. It rounds displacement, normalizes its sign and stores uint8 values. This is a compact blur-vector field, not a complete sampled PSF for arbitrary curved motion. Preserve that distinction when connecting it to a non-blind solver. Our full exposure trajectory operator is an alternative representation; its greater expressiveness alone is not a novelty or performance result.

Before integration, pin the revision and record the exact preprocessing terms; no explicit code grant was located in the inspected root/README, and checkpoint rights remain unchecked. Define reference fixtures before adapting anything: known constant rotations, curved/reversing trajectories, spatial variation, timing offsets and declared shutter semantics. Compare decoded vectors in their compatible regime and full reblur predictions against independent rendering. Keep any line-kernel conversion labeled as an additional approximation. Evaluate physical fidelity on held-back local intervals after calibration assessment.

## Component 2: published non-blind restoration reference

Use [DPIR](https://github.com/cszn/DPIR) as the first reproduction target: published plug-and-play HQS with the DRUNet denoiser, including a grayscale model suitable for the local sensor. Its [repository license](https://github.com/cszn/DPIR/blob/master/LICENSE) is MIT. Protocol 003 has now integrated the published prior and verified upstream network/compatible-loop equivalence; [execution details](dpir-integration.md) record checkpoint provenance and the limits of those checks. Full official benchmark reproduction remains pending.

First reproduce the released uniform-kernel deblurring path with fixed source/checkpoint hashes and reference outputs. Then retain its denoiser and schedule while replacing the FFT data step with a tested solve using our spatial operator and adjoint. Validate the iterative replacement against the FFT solution on equivalent circular, uniform-kernel fixtures before testing spatially varying blur. Report this as a DPIR adaptation, separately from the original baseline. Dedicated tests must cover preprocessing, denoiser normalization, schedule, boundaries, solves and CPU/MPS parity.

[DECUN](https://github.com/6zhc/DECUN) remains the relevant existing unrolled non-blind alternative from the shared discussion. Our compact CNN/HQS implementation is not DECUN. Its released FFT-based implementation also requires adaptation for spatially varying blur; its convergence claims do not automatically transfer to that adaptation.

After baseline reproduction, freeze comparisons that change one component at a time: hold the restorer fixed while comparing blur models, then hold the blur model fixed while comparing restorers. Only then test joint improvements and optional uncertainty mechanisms. Keep original benchmark conventions and independently reserved evaluation groups.

## Actual SSD use to date

The new pipeline inventoried capture 120113 (681 images, 271,037 raw IMU samples), checked image/metadata joins and audited legacy alignment. It has not trained the new restoration models on SSD images or produced a validated restoration-quality evaluation on them. The reported learned PSNR results use procedural synthetic images. Legacy version 0 restoration artifacts are separate historical work, not outputs of the new model.

A fresh file listing also finds a camera timestamp CSV under capture 123513; this is evidence of additional metadata, not yet a verified complete image/IMU capture. Re-inventory all six regimes before repeating earlier missing-data statements. Local unpaired images may support calibration diagnosis and qualitative restoration, but PSNR/SSIM restoration claims require accepted references.
