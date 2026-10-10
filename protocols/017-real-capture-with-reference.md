# Protocol 017: real capture with a sharp reference and gyro

**Status: DRAFT, 10 October 2026. Not frozen. No capture has been made.** It is frozen
(tag `freeze-017`) after the auditor's review and the user's choices in §8, **before any
evaluation capture is acquired**. Pilot captures (for §5's variance estimate) are labelled
pilot and never enter the evaluation set. Decision record: 002 Amendment 2 part 6b ("real
capture with ground truth: yes").

## 1. Purpose

A small paired real dataset gives the first real-world PSNR/SSIM/LPIPS for M0 against B6,
with the camera–IMU rig's own calibration. Each pair is a blurry exposure, the gyro stream
and a sharp reference at the blurry exposure's reference pose (the exposure midpoint, A2).

It complements GyroVD-Real (R1, unpaired) and V1 (paired, but synthetic blur). Results are a
separate table. They are not added to the S/V1/R1 Holm family unless 002 is amended before
any evaluation capture is acquired.

## 2. Reference design (user decision required before freezing)

The reference must not use the evaluated method or our H (002 §1.3). The candidates are
below; §2.1 and §2.2 give the requirements for each.

| Design | How the reference is made | Main risk |
| --- | --- | --- |
| **A. Beam-splitter dual camera** (RealBlur's design) | A second, synchronized camera behind a beam splitter takes a short exposure centred on the blurry exposure's midpoint | Hardware; alignment and colour between cameras; about 50 % light loss per camera |
| **B. Motorized rotation stage** | The camera rotates with a programmed profile; the reference is a short exposure taken while stopped at the midpoint angle in a repeat run | Repeatability; realism of the motion |
| **C. Short frames + gyro warp** | Sharp short exposures warped to the midpoint by the gyro rotation | **Not allowed as the primary reference:** it uses the same gyro and calibration as H (circular) |

Recommendation: **A** if hardware allows, otherwise **B**.

### 2.1 Design A requirements

- **Timing.** The reference exposure is centred on the blurry exposure's midpoint. The
  trigger scheme is specified here, and the §3 LED/strobe timing check is run on **both**
  cameras.
- **Alignment.** The camera-to-camera geometric mapping (the beam splitter's residual
  homography) and the photometric/colour mapping (colour chart, response curves) are fitted
  on calibration captures and then frozen. They are never fitted per pair, and never on
  restorations (002 §1.3).
- **Light loss.** Each camera receives about half the light. The blurry camera is
  therefore noisier than in normal use, and the ISO/exposure consequences are recorded.

### 2.2 Design B requirements

- The camera is mounted with the lens's entrance pupil (no-parallax point) on the rotation
  axis; otherwise rotation induces translation.
- The reference pose comes from the stage's encoder timestamps, never from the gyro (which
  would reuse H's calibration, as in C).
- Prefer a multi-axis stage replaying real hand-shake profiles (e.g. gyro traces from the
  GyroBlur/GyroVD releases, if their licences permit this use). With a single-axis stage,
  "1-D blur only" is stated as a scope limit.

## 3. Rig calibration and synchronization (frozen before any evaluation capture)

Calibration uses separate calibration recordings, never evaluation captures.
- **Intrinsics and distortion:** checkerboard or ChArUco. Accepted if the reprojection
  RMS ≤ 0.3 px.
- **Camera–IMU rotation and time offset:** from rotation-rich calibration recordings
  (several axes, with angular acceleration).
  - The **primary** estimate comes from an established calibration tool (licence checked).
  - Our forward-floor fit is a **cross-check**, because it tunes the calibration to our H's
    error structure. Both are reported.
  - Accepted if the 95 % half-width of t_d induces ≤ 0.25 px at the rig's 95th-percentile
    angular rate, and the axis error is ≤ 0.1°.
- **Exposure timing semantics:** the camera timestamp event (start, middle or end of
  exposure), verified with an LED or strobe.
- **Readout:** the shutter type is verified; if rolling, the readout time is measured.
- **Gyro bias and noise:** from static intervals in each session.
- **Radiometry:** black level, linearity and saturation, from dark and flat captures.
- **Channels and geometry.** If the camera is monochrome (the drone rig's Blackfly may be),
  the single channel is replicated to 3 channels for M0 and B6 and scored on one channel.
  Both methods are then off-distribution, and this is stated. The pixel pitch and
  resolution, against S's 1280 × 720, are recorded: they affect the pose count, the motion
  field's scale and GyroDeblurNet's receptive field.

Hardware is mounted rigidly. Calibration is shared only across unchanged mounting (002
§1.2), and every session records its own static interval.

## 4. Pair acceptance (fixed before viewing any restoration output)

Follows 002 §1.3:
- landmark registration of the reference to the blurry midpoint pose: median ≤ 0.25 px,
  95th percentile ≤ 0.5 px;
- **residual blur** of the reference: a slanted-edge target in every scene. The excess of
  the reference's 10–90 % edge-rise width over a stationary capture of the same target is
  ≤ 0.25 px;
- measured reference noise, and fixed saturation and dynamic-object masks;
- every rejected pair is recorded with its reason before any method output is viewed.

## 5. Scenes, sessions and size

- Static scenes, with texture and depth variety recorded.
- **Translation.** For hand-held design A, translation is present and H is rotation-only
  (A2), so M0 is handicapped by design, which is realistic. The accelerometer is not
  reliable for this (Hu et al. 2016). Translation is therefore stratified by a proxy fixed
  before capture: distant scenes (all content beyond a fixed depth) against near scenes.
  For design B it is zero by construction (§2.2).
- Groups are scenes × sessions. No scene or session crosses evaluation and calibration.
- Size comes from a pilot of variance between groups (002 §1.3). Until the size rule is
  met, results are descriptive and support no claim.

## 6. Analysis

- M0 against B6, both S-trained and zero-shot (F2), with B0 and DPIR as reference rows.
- **Calibration fairness:** B6 receives the same calibrated gyro (axes, t_d, bias), through
  the released generator at the rig's K and resolution. Without this, the comparison would
  mix calibration with method.
- PSNR, SSIM and LPIPS (002 §5) on the **accepted support**: the data-term support (A2)
  minus §4's saturation and dynamic masks. Group bootstrap per A6.
- The rig's calibration is the frozen §3 output. Any per-image fit (015 F) is a separate,
  labelled row.

## 7. Exclusions

- No retakes or selection after viewing blur or outputs. Every acquired evaluation capture
  is either accepted by §4 or logged as rejected.
- Pilot captures never enter the evaluation set.

## 8. Open user decisions

- Reference design: A or B (§2).
- The camera(s) and IMU to use: the existing Blackfly + Yost rig, or another.
- Indoor or outdoor scenes; the distance threshold for the translation strata; the target
  number of pilot groups.
