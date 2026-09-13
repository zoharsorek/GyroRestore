# Thesis midway summary

**Latest update:** [IRCNN parameter-learning result](docs/ircnn-parameter-learning.md).
Original frozen IRCNN is integrated, eight penalties were trained on MPS, and fixed/learned
variants passed the real-data smoke. DPIR and a shared scalar outperformed the learned
stage penalties in the small procedural comparison. Full benchmark validation remains pending.

**Current Component 1 implementation:** [GyroDeblurNet integration](docs/gyrodeblurnet-integration.md).
The official CVPR 2025 generator and complete network are now copied verbatim, tested and
connected through a physical interface to DPIR. CPU/MPS checkpoint parity and one full-size
official sample have run. This supersedes the earlier literature-only status below.
The remainder is a historical snapshot; use the README and integration report for current code.

**As of 13 September 2026.** The two components are connected and tested in software.
Component 2 now uses an existing published pretrained method. We have not yet validated
the complete system on the physical camera, reproduced a full public benchmark, or
demonstrated a novel improvement over previous work.

## 1. The project in one picture

```mermaid
flowchart TD
    G["Gyro measurements + sample times"] --> C1["1. Predict motion blur across the image"]
    K["Camera calibration + exposure timing"] --> C1
    C1 -->|"Blur operator H + its adjoint"| S["2a. Physical image correction"]
    Y["Observed blurry image"] --> S
    S --> D["2b. Pretrained DRUNet image refinement"]
    D -->|"Repeat physical correction + refinement: 8 stages"| S
    D --> O["Restored image estimate + mask + solver diagnostics"]
```

Component 1 describes **how this exposure blurred the scene**. Component 2 uses that
description to **estimate the sharp image**. The initial estimate is the observed image.
The blur model stays fixed during the current restoration loop; joint calibration
refinement is not implemented.

The physical correction asks whether blurring the current estimate reproduces the
observation. The learned refinement supplies image information that deconvolution alone
cannot reliably recover. The resulting image is an estimate, not automatically ground truth.

## 2. Component 1 — gyro to spatially varying blur

| Question | Current answer |
| --- | --- |
| Input | Timestamped gyro angular rates; camera exposure start/end; image dimensions; camera intrinsics; camera–IMU orientation; clock mapping; gyro bias. These calibration quantities must be supplied and validated. |
| Processing | Integrate rotations, project image coordinates through the camera geometry, and average the image warps across the exposure. |
| Output | An executable spatial blur operator **H**, its exact discrete adjoint **Hᵀ**, exposure trajectories/weights, and a geometric valid-pixel mask. |
| What H means | Given a candidate sharp image, H predicts the corresponding blurry image. It represents spatially varying blur without requiring a huge stored kernel at every pixel. Hᵀ maps image mismatch back into the reconstruction update; it is not the inverse blur. |
| Previous work | The email's **DeepGyro, WACV 2019** is the explicit reference. Its published preprocessing outputs encoded horizontal/vertical blur vectors from exposure endpoints, including row timing. That representation is not a complete curved-trajectory PSF. |
| What we actually use | Our independently implemented exposure operator and raw-data readers. DeepGyro preprocessing has been inspected but has **not** been reproduced or integrated. Existing version 0 alignment is a development reference. |
| Status | Numerical and independent simulation checks pass on declared fixtures. Physical calibration and direct comparison with previous gyro-to-blur work remain pending. |

The current model covers rotational motion, a static scene, and a declared global-shutter,
linear, undistorted image. Translation/parallax, moving objects and rolling shutter are
not solved by the current operator. Accelerometer data is preserved but does not drive it.

**Existing alignment:** the parent legacy CSV selects 159 frames; the filtered version
contains 34,553 IMU rows across 91 frames. We reproduced the selection. It uses host-clock
exposure grouping and discards embedded device timestamps, so its physical timing accuracy
still needs validation. We will reuse and audit it rather than repeat it as absent work.

**Improvement to investigate:** compare the previous blur representation with our full
exposure trajectory, especially for changing/reversing motion and calibration errors.
Hold the restoration method fixed during this comparison. A richer representation or
cleaner implementation alone does not establish novelty.

## 3. Component 2 — known blur to restored image

| Question | Current answer |
| --- | --- |
| Input | The observed image, Component 1's H/Hᵀ, a fixed observation mask, an estimated noise standard deviation, and pretrained DRUNet weights. No sharp reference is supplied at inference. |
| Existing method | **DPIR: plug-and-play restoration using HQS and a pretrained DRUNet denoiser.** We reuse its published architecture and logarithmic noise/penalty schedule with attribution. |
| Our adaptation | Replace the uniform circular-blur FFT data step with an iterative solve supporting the spatial H/Hᵀ. Alternate that solve with frozen DRUNet refinement for eight stages. |
| Output | A floating-point restored image, a separate display preview, the valid-pixel mask, checkpoint identity and each solve's iterations/residual/convergence status. |
| Status | Published weights load; upstream network and compatible uniform-blur loop checks pass. The spatial adaptation runs on synthetic data and is available through `restore --method dpir`. Full benchmark and real-camera quality validation remain pending. |

The new DPIR integration is distinct from our earlier small CNN/HQS and proximal-gradient
training experiments. Those remain development controls. DPIR's 32.6-million-parameter
pretrained denoiser is frozen; we have not trained or fine-tuned it on SSD images.

Our inference currently uses right/bottom replication padding and omits upstream recursive
tiling and alternating augmentation. We disclose these differences instead of calling the
whole adapted pipeline an unchanged DPIR reproduction.

**Improvement to investigate:** first establish the published baseline, then test the value
of spatial physics and, later, selected robustness/refinement changes. Hold the blur model,
data and compute budget fixed when comparing restoration variants.

## 4. How we test and measure success

Software correctness, physical accuracy and restoration quality are separate claims.
Passing one does not imply the others. Thresholds below come from Protocols 002–003;
they are project criteria fixed before the applicable implementation/evaluation.

| Test | Metric / acceptance | Current evidence |
| --- | --- | --- |
| Component 1: numerical operator | Relative adjoint error <1e-9 in float64 / <1e-5 in float32; derivative error ≤1e-3 away from knots. | Dedicated tests pass. This checks the mathematics implemented. |
| Component 1: independently rendered blur | Relative rendering RMS error ≤1e-3 on declared fixtures. | Smooth curved-motion simulation: 7.36e-6 at 128 exposure samples. This is simulated evidence. |
| Component 1: real projected motion | Held-out image-motion error: median ≤0.25 pixel; 95th percentile ≤0.5 pixel. | Pending calibrated comparison with independently observed image motion. |
| Component 1: real blur/detail response | Mean absolute directional MTF error ≤0.05 over a calibration-supported frequency band. MTF measures how well contrast survives at different detail sizes. Include stationary optics/sensor response. | Physical edge/target validation pending. A single edge does not recover a unique 2D kernel. |
| Component 2: published prior fidelity | Strict checkpoint loading; upstream float32 network max absolute difference ≤1e-6. | Observed difference 0 on the deterministic 32×40 CPU fixture. |
| Component 2: physical solve | Independent periodic FFT and masked dense-equation agreement; residual and convergence for each solve. | Tests pass. Eight-stage compatible upstream FFT-loop fixture matches exactly with the same pretrained denoiser. |
| Component 2: image quality | **PSNR ↑** measures pixel fidelity; **SSIM ↑** measures structural similarity; **LPIPS ↓** measures learned perceptual difference. Use accepted sharp references and fixed evaluation rules. | PSNR measured on procedural development cases. SSIM evaluator fixtures exist; full public PSNR/SSIM evaluation and LPIPS integration remain pending. |
| Device / practicality | CPU–MPS numerical agreement, median/p95 runtime, peak memory, failure rate and retained image area. | Pretrained DRUNet MPS max difference 1.01e-6 on the fixture. Full-resolution DPIR latency/memory profiling is pending. |

**Current software evidence:** 288 tests pass with 100% statement and branch coverage.
This includes hardware MPS checks; it is not a research-quality score.

**Current DPIR smoke result:** one 32×32 procedural case improved from 30.10 dB input
PSNR to 38.56 dB after restoration, with all eight solves converged. This is an integration
check, not a benchmark. Do not compare it directly with the earlier 38.39 dB compact-model
result: the cases and settings differ.

**How we measure improvement:** use identical inputs, reference images, masks and permitted
data; vary one component at a time. Report paired gains and uncertainty across independent
scene/session groups, not thousands of neighboring frames treated as independent samples.
The near-SOTA target is relative to a named, reproduced eligible baseline: one-sided 95%
lower PSNR bound above −0.20 dB, SSIM bound above −0.005 and compatible LPIPS upper bound
below +0.010. No such claim is currently supported.

Reblurring residuals and visual sharpness are useful on unpaired real data, but cannot
prove that the recovered detail is correct. Reference-based quality and numerical solve
convergence are both required at their appropriate gates.

## 5. SSD data, including the new short-exposure capture

Source: `/Volumes/PortableSSD/Zohar Research/Data_acquisition_ReadMe.docx`, rechecked
13 September. Common nominal setup: FLIR Blackfly with NIR cutoff, 8 mm lens,
1920×1200 format, 3.45 µm pixel pitch, OD 1 ND filter, Yost gyro configured at 2 kHz.

| Capture | README specification | Current use / availability |
| --- | --- | --- |
| `capture_20251215_120113` | 5 Hz; **190 ms exposure**; about 380 nominal IMU intervals/exposure. | 681 TIFFs and 271,037 IMU samples inventoried. Used for intake/alignment diagnosis and legacy development; not new-model training or validated restoration-quality scoring. |
| `capture_20251215_123513` | 60 Hz configured; **2 ms exposure**; about **four nominal IMU intervals/exposure**. | Partial snapshot described below. Useful prospective low-blur/noise and detail-preservation control. |

**New capture snapshot, 13:32 Israel time:** 58 readable, checksummed grayscale uint16
TIFFs (`000000`–`000057`), each 1200×1920. The camera CSV lists **3,448 unique frames**
and confirms 2 ms for every exposure. Thus **3,390 expected TIFFs were not present** at
inspection. No `imu_yost.csv` or AVI was found in this folder. The listing was stable
during the read, but later transfer may change it. This is an intake snapshot, not a
completed calibrated manifest.

**Cadence discrepancy:** camera timestamps span 107.24 seconds, with median spacing
**33.34 ms** and an average logged rate of **32.14 frames/s**, versus 60 Hz in the README.
Some intervals are about 16.66 ms and the longest is 400.03 ms. This may involve acquisition
or recording gaps; the cause has not been established. Use measured timestamps, not an
assumed fixed 60 Hz interval.

Why its short exposure matters:

- It can test whether restoration preserves already useful detail and avoids amplifying noise.
- Four nominal gyro intervals make timing, sample gaps and motion bandwidth especially
  consequential. Extra interpolation cannot recover motion that was never sampled.
- At equal illumination/aperture/filter/gain, 2 ms collects about 1/95 the photons of
  190 ms. Actual noise and gain must be measured; this is not a measured SNR ratio.
- It is **not automatically a sharp reference** for the long-exposure recording. Different
  frames/captures require correspondence, registration and independent reference acceptance.
- Even ideal 60 Hz recording with 2 ms exposures observes only 12% of each frame period.
  Averaging these frames is not equivalent to a continuously exposed long-shutter image.

The four other regimes remain listed in the registry but their locations/contents are
unverified. No SSD recording has yet supplied accepted sharp targets for the new pipeline.

## 6. What is open and what happens next

1. **Complete the new capture intake:** obtain/locate its remaining images and matching
   IMU stream; explain recorded timing gaps. Preserve exposure-specific handling.
2. **Validate Component 1:** recover device-clock timing, assess camera/IMU calibration,
   compare against DeepGyro's declared representation, and test held-out motion/MTF accuracy.
   Additional capture is conditional on what existing data can establish.
3. **Establish Component 2's baseline:** run the complete released evaluation under its
   original conventions, then compare the spatial adaptation on the same accepted data.
4. **Test improvements separately, then together:** previous versus proposed blur model
   with one restorer; previous versus proposed restorer with one blur model. Freeze
   settings and independent evaluation groups before confirmatory testing.
5. **Resolve novelty through evidence:** correlated calibration uncertainty is implemented
   experimentally but did not help the earlier diagnostic. It is optional; no successful
   novelty claim currently rests on it.

The central remaining question is now scientific: **does the calibrated gyro model plus
published restoration baseline improve real and benchmark images reliably?** The software
can support that experiment, but the required data/calibration/comparison evidence is unfinished.

## Evidence and implementation references

- [DPIR integration and usage](docs/dpir-integration.md)
- [Exact DPIR integration measurements](reports/protocol003-dpir.json)
- [New capture intake snapshot](reports/capture123513-intake-snapshot.json)
- [Data and calibration contracts, including legacy alignment](docs/data-and-benchmarks.md)
- [Protocol 002: physical and benchmark acceptance](protocols/002-data-and-benchmarks.md)
- [Protocol 003: published-prior integration acceptance](protocols/003-published-prior.md)
- [DeepGyro official preprocessing reference](https://github.com/jannemus/DeepGyro)
- [DPIR official implementation](https://github.com/cszn/DPIR)
