# Data and benchmark contracts

## Local acquisitions

### Specifications already available

The acquisition README, rechecked on 13 September 2026 (SHA256 `09a9763909e2adb237acd7fd13ead6630a16a2fd2351d113b2717c8c00669ac5`), supplies FLIR Blackfly/NIR-cutoff camera family, 8 mm focal length, 1920×1200 format, 3.45 µm pixel pitch, all six exposure/frame-rate combinations and OD1 filter use. It specifies a Yost 3-Space Data Logger v3 Core, configured at 2 kHz, gyro values in rad/s and acceleration in g. These specifications are known; they should not be requested again as missing inputs.

They imply nominal `fx = fy = 8 / 0.00345 ≈ 2318.84` pixels, assuming the stated pitch/format applies without binning or resizing. A centered principal point `(959.5, 599.5)` is an initialization assumption under zero-based pixel-center coordinates, not a measurement. The README does not supply fitted intrinsics/distortion, camera–IMU rotation, a calibrated common clock, gyro bias/noise or radiometric calibration. Camera family alone also does not identify the exact model's timestamp event/shutter behavior.

The README's camera/PC timestamp descriptions are reversed relative to the supplied acquisition script: `system_time_ns = time.time_ns()` is PC time, whereas `hardware_timestamp_ns = image_result.GetTimeStamp()` is camera time. The script estimates a first-frame offset and assumes exposure-start semantics; neither establishes calibrated camera–IMU synchronization. Retain this discrepancy as acquisition evidence.

The next calibration task is to initialize from the known specifications and assess which remaining quantities are identifiable from the existing development images/IMU. Hold back independent intervals to validate any estimates. Additional acquisition is conditional on missing excitation, reference information or failure to meet the physical validation gates; it is not an automatic prerequisite. Nominal initialization does not make the current manifest physically calibrated.

### Existing version 0 alignment

The legacy alignment is already implemented. `version_0/imu_data_cleansing.py` assigns IMU host timestamps to the camera's normalized exposure windows and retains frames with 380 ± 10 samples (190 ms at the configured 2 kHz). A read-only audit on 13 September 2026 independently reproduced all 159 selected frame IDs and their sample counts from the raw timestamps. The legacy raw camera/IMU CSV hashes match mounted recording 120113.

`version_0/imu_yost_aligned_filtered.csv` contains 34,553 rows across 91 frames, selected from the parent aligned file's 60,352 rows across 159 frames. Every retained frame keeps its complete parent row sequence; gyro values differ by at most 9.02e-17. Thus this file demonstrates frame selection, not additional temporal gyro filtering. All retained rows fall inside their assigned legacy exposure windows. The producer and selection rationale for this secondary 91-frame subset have not been located. Its SHA256 is `5aca2d2a526bf5debcfe6b3f392bd746b989a2ac7e3b1e58d3cf16ee1fbeedca`.

Reuse these assignments as a version 0 development reference. They do not yet establish physical synchronization: the aligned export discards embedded IMU device timestamps, contains only 1,547 distinct host timestamps for 34,553 samples, and the downstream PSF code assumes uniform 0.5 ms sampling. The remaining task is to preserve the raw device counters, assess the legacy clock mapping and camera–IMU orientation, and validate the resulting motion predictions on held-back development intervals. Do not redo frame grouping as if it were absent, or promote the selected frames to a calibrated or independent test set solely because alignment exists.

`configs/data-registry.json` lists all six regimes from the acquisition notes. `manifests/120113.json` records checksums and exact frame/exposure joins for the complete mounted recording. Raw TIFFs and CSVs remain outside Git. Capture 123513 is now partially present; the other four locations remain unverified. No neighboring frames are assigned to an independent test split. Recording 120113 is permanently development data because it was already inspected and used by the legacy work.

### New capture 123513: partial snapshot

The README specifies 60 Hz and 2 ms exposure, with OD 1 ND filter and 2 kHz IMU. A read-only snapshot at 13:32 Israel time on 13 September found 58 readable/checksummed 1200×1920 uint16 TIFFs, a 3,448-frame camera CSV and no IMU CSV or AVI. All logged exposures are 2 ms, but median camera spacing is 33.335704 ms and average logged cadence is 32.1421 frames/s; do not replace these observations with the configured 60 Hz rate. The cause of the cadence difference is unresolved. All available TIFF IDs join uniquely, with 3,390 logged images unavailable at inspection. This does not infer that transfer has finished.

The [intake snapshot](../reports/capture123513-intake-snapshot.json) records hashes and availability without pretending to be a calibrated image–IMU manifest. The [midway summary](../MIDWAY_SUMMARY.md) explains its short-exposure/noise role. Four nominal IMU intervals per exposure and sparse temporal coverage require different timing and synthesis treatment from 190 ms capture 120113. Short exposure alone supplies neither a sharp reference nor cross-capture correspondence.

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

These named conventions were checked against the official [GyroDeblurNet evaluator](https://github.com/hmyang0727/GyroDeblurNet/blob/ff8beec5d0af6e8e132bbff1db19ce46247ce869/test.py) and [GyroDVD evaluator](https://github.com/rimchang/GyroDVD/blob/67f0e95fe733f2c6ca03c3c87e8a34633aee4440/evaluation/eval_Syn/evaluate_GyroVD_Syn.py). Protocol 005 subsequently adds verbatim GyroDeblurNet source and a one-image released-checkpoint smoke run; see [current integration](gyrodeblurnet-integration.md). Evaluator compatibility fixtures do not substitute for released-checkpoint reproduction.

`score_predictions` retains every expected case, uses the preregistered input fallback for missing/nonfinite/wrong-shape outputs, and rejects extra IDs. It does not execute an external network or expose references to inference. Method timeout enforcement, release-specific inference environments and LPIPS weights remain future integration work.

`paired_groups` reports official-style frame means separately from equal-group inference, requires identical IDs/group assignments across training seeds, and rejects one-campaign population inference. Its bootstrap is conditional on the finite trained-seed ensemble; it is not a crossed or multiway bootstrap. `holm` supplies the multiplicity correction, but does not invent p-values or automatically authorize a research claim.

## External baseline workflow

`configs/external-assets.json` pins inspected source revisions and keeps code, data and checkpoint permissions separate. No listed external baseline is presently eligible for a quality claim. Once the relevant assets are accessible:

1. Record each source, data and checkpoint license/evidence and SHA256; preserve required notices. Dataset CC-BY does not grant code or checkpoint rights.
2. Build a separate locked environment for each eligible released method, outside this package. Preserve CUDA-only dependencies as a declared hardware requirement.
3. Generate an immutable input-only manifest and output-ID contract. Include gyro-to-field preprocessing and transfer in total latency.
4. Reproduce the published checkpoint with its official evaluator. Resolve deviations larger than 0.05 dB or 0.001 SSIM before comparing our model.
5. Keep unchanged external checkpoints, matched-data retraining and real-data adaptation in separate tables. Freeze budgets and independent groups before full training.

The project uses independently written physics/solvers and an attributed MIT-licensed DPIR architecture/schedule adaptation. The pretrained grayscale prior has integration evidence, not a reproduced benchmark result; see [DPIR integration](dpir-integration.md). `tifffile` and `scikit-image` use BSD-style terms; their pinned package distributions carry their notices. Checkpoint/data terms remain asset-specific.
