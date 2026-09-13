# Data and benchmark contracts

## Local acquisitions

`configs/data-registry.json` lists all six regimes from the acquisition notes. `manifests/120113.json` records checksums and exact frame/exposure joins for the mounted recording. Raw TIFFs and CSVs remain outside Git. The five missing recordings remain unassigned; no neighboring frames are assigned to an independent test split. Recording 120113 is permanently development data because it was already inspected and used by the legacy work.

Intake preserves uint8/uint16 values and reads one TIFF at a time. It rejects stacks, palettes and undeclared orientation. It reports missing/duplicate/corrupt images, unsupported shape, unbracketed exposures and excessive IMU gaps. Device timestamps remain integers until calibrated clock differences are formed. Batched host arrivals are diagnostic evidence, not a clock estimator.

`Calibration` requires a version and evidence description, image shape, intrinsics, camera-from-IMU rotation, gyro bias in rad/s, two affine clocks, start/end timestamp semantics, black/white code levels, normalized read-noise variance, maximum permitted IMU gap, and the declared `linear_undistorted`/`global` image model. A populated record is a declaration, not proof that the physical calibration gate passed. Nonlinear ISP images, uncorrected distortion, rolling shutter, translation/parallax and moving objects require separate models/validation. Meaningful bit depth is never inferred from the uint16 container.

Identity metadata should provide dataset/version, capture, independent scene/session/mount groups, split, inspection history and access/redistribution evidence. Missing identity fields remain unknown and cannot satisfy Freeze A/B. References are optional and currently absent. Exposure duration or a matching filename alone does not establish a sharp reference or registration.

The pixel transform applies crop, half-pixel bilinear resize, clockwise quarter turns and optional horizontal flip to both image geometry and poses. Crop tests verify supported halo interiors. Resize is a declared new sampling approximation; it is not guaranteed to commute with blur. Full-frame learned tiling/halos for every iterative stage are not implemented or certified by the crop test.

## Benchmark evaluators and adapters

| Dataset | Implemented contract | Remaining before a benchmark claim |
| --- | --- | --- |
| GyroBlur-Synth | RGB uint8 reference; prediction clipped, multiplied by 255 and truncated; PSNR/SSIM before display gamma. Exact ID/failure accounting. | Actual dataset manifest, gyro/crop-coordinate adapter, checkpoint terms, official reproduction and matched-data training. |
| GyroDVD synthetic | GT rotates clockwise; saved byte predictions become float32/255; optional alpha removed; 77 sequences × 96 scored frames after two-frame end trimming. | Actual sequences/gyro adapter and isolated skimage 0.17.2 reproduction. Current adapter uses pinned 0.25.2 with explicit equivalent settings, not a claim of legacy reproduction. |
| RealBlur-J/R and RSBlur | Assigned image-only transfer/reference roles in Protocol 002. No gyro is invented. | Actual data manifest, radiometry, reference/alignment conventions and official evaluators. |
| Local recordings | Read-only TIFF/CSV joins, calibration records and real restoration CLI. | Other five paths, calibration, independence, radiometry and valid reference evidence. |

These named conventions were checked against the official [GyroDeblurNet evaluator](https://github.com/hmyang0727/GyroDeblurNet/blob/ff8beec5d0af6e8e132bbff1db19ce46247ce869/test.py) and [GyroDVD evaluator](https://github.com/rimchang/GyroDVD/blob/67f0e95fe733f2c6ca03c3c87e8a34633aee4440/evaluation/eval_Syn/evaluate_GyroVD_Syn.py). No external restoration source was copied. Evaluator compatibility fixtures do not substitute for released-checkpoint reproduction.

`score_predictions` retains every expected case, uses the preregistered input fallback for missing/nonfinite/wrong-shape outputs, and rejects extra IDs. It does not execute an external network or expose references to inference. Method timeout enforcement, release-specific inference environments and LPIPS weights remain future integration work.

`paired_groups` reports official-style frame means separately from equal-group inference, requires identical IDs/group assignments across training seeds, and rejects one-campaign population inference. Its bootstrap is conditional on the finite trained-seed ensemble; it is not a crossed or multiway bootstrap. `holm` supplies the multiplicity correction, but does not invent p-values or automatically authorize a research claim.

## External baseline workflow

`configs/external-assets.json` pins inspected source revisions and keeps code, data and checkpoint permissions separate. No listed external baseline is presently eligible for a quality claim. Once the relevant assets are accessible:

1. Record each source, data and checkpoint license/evidence and SHA256; preserve required notices. Dataset CC-BY does not grant code or checkpoint rights.
2. Build a separate locked environment for each eligible released method, outside this package. Preserve CUDA-only dependencies as a declared hardware requirement.
3. Generate an immutable input-only manifest and output-ID contract. Include gyro-to-field preprocessing and transfer in total latency.
4. Reproduce the published checkpoint with its official evaluator. Resolve deviations larger than 0.05 dB or 0.001 SSIM before comparing our model.
5. Keep unchanged external checkpoints, matched-data retraining and real-data adaptation in separate tables. Freeze budgets and independent groups before full training.

The project currently uses independently written restoration code plus separately licensed numerical/image libraries. `tifffile` and `scikit-image` use BSD-style terms; their pinned package distributions carry their notices. Checkpoint/data terms remain asset-specific.
