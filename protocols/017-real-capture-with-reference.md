# Protocol 017: real capture with a sharp reference and gyro

**Status: DRAFT, 10 October 2026. Not frozen. No capture has been made.** It is frozen
(tag `freeze-017`) after the auditor's review and the user's choices in §2, and before any
capture is evaluated. Decision record: 002 Amendment 2 part 6b ("real capture with ground
truth: yes").

## 1. Purpose

A small paired real dataset gives the first real-world PSNR/SSIM for M0 against B6, with
the camera–IMU rig's own calibration. Each pair is a blurry exposure, the gyro stream and a
sharp reference at the blurry exposure's reference pose (the exposure midpoint, A2).

It complements GyroVD-Real (R1, unpaired) and V1 (paired, but synthetic blur). Results are a
separate table. They are not added to the S/V1/R1 Holm family unless 002 is amended before
any capture is evaluated.

## 2. Reference design (user decision required before freezing)

The reference must not use the evaluated method or our H (002 §1.3). Candidates:

| Design | How the reference is made | Main risk |
| --- | --- | --- |
| **A. Beam-splitter dual camera** (RealBlur's design) | A second, synchronized camera behind a beam splitter takes a short exposure at the blurry exposure's midpoint | Hardware: second camera, splitter, alignment; colour/response difference between cameras |
| **B. Motorized rotation stage** | The camera rotates on a stage with a programmable profile; the reference is a short exposure taken while stopped at the midpoint angle in a repeat run | Stage repeatability must be ≤ 0.25 px at the image edge; no hand-shake realism |
| **C. Short frames + gyro warp** | Sharp short exposures before and after, warped to the midpoint by the gyro rotation | **Not allowed as the primary reference:** it uses the same gyro and calibration as H (circular) |

Recommendation: **A**, as RealBlur did, if hardware allows; otherwise **B**, with
hand-held realism documented as out of scope.

## 3. Rig calibration and synchronization (frozen before any evaluated capture)

Calibration uses separate calibration recordings, never evaluation captures.
- **Intrinsics and distortion:** checkerboard or ChArUco, with a reprojection-error
  acceptance threshold fixed here before calibration.
- **Camera–IMU rotation and time offset:** from rotation-rich calibration recordings
  (several axes, with angular acceleration). Either an established tool, with its licence
  checked, or our forward-floor fit on calibration data only. Reported with uncertainty.
- **Exposure timing semantics:** the camera timestamp event (start, middle or end of
  exposure), verified with an independent check such as an LED or strobe.
- **Readout:** the shutter type is verified; if rolling, the readout time is measured.
- **Gyro bias and noise:** from static intervals in each session.
- **Radiometry:** black level, linearity and saturation, from dark and flat captures.

Hardware is mounted rigidly. Calibration is shared only across unchanged mounting (002
§1.2), and every session records its own static interval.

## 4. Pair acceptance (fixed before viewing any restoration output)

Follows 002 §1.3:
- landmark registration of reference to blurry midpoint pose: median ≤ 0.25 px, 95th
  percentile ≤ 0.5 px;
- residual blur of the reference ≤ 0.25 px on the evaluated target regions of interest;
- measured reference noise, and fixed saturation and dynamic-object masks;
- every rejected pair is recorded with its reason before any method output is viewed.

## 5. Scenes, sessions and size

- Static scenes, with texture and depth variety recorded. Translation is measured or
  bounded by design (e.g. rotation about the optical centre for design B).
- Groups are scenes × sessions. No scene or session crosses evaluation and calibration.
- Size comes from a pilot of variance between groups (002 §1.3). Until then the result is
  labelled descriptive.

## 6. Analysis

- M0 against B6 (S-trained, zero-shot, per F2), with B0 and DPIR as reference rows.
- PSNR/SSIM on the accepted support; group bootstrap per A6.
- The rig's calibration is the frozen §3 output. Any per-image fit (015 F) is a separate,
  labelled row.

## 7. Open user decisions

- Reference design (§2).
- The camera(s) and IMU to use: the existing Blackfly + Yost rig, or another.
- Indoor or outdoor scenes, and the target number of groups for the pilot.
