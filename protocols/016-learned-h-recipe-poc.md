# Protocol 016: learned H-recipe network, proof of concept

**Status: DRAFT, 10 October 2026. Not frozen. Nothing trained, nothing implemented.** It is
frozen (tag `freeze-016`) after the auditor's review and before any training or POC output.

## 0. Decision record (user, 10 October 2026)

- "I dont think training M0 is essential right now. we can have results for our pipeline
  with the off-the-shelf pre trained weights as a baseline for our pipeline, and then test
  against the same pipeline after training a NN to generate the recipe of H (which should
  have a dedicated training curriculum)".
- **Recipe form:** a full recipe, not low-dimensional corrections.
- **Inputs:** no image input; rolling shutter later; a single plane for depth; a tokenizer
  f(value, μ, σ, time) followed by a 1-D convolutional encoder; the accelerometer as
  optional channels.
- "lets start with what we have for a POC before downloading anything".

These reverse:
- the 2026-09-26 rule "H derived zero-shot from gyro, exposure and intrinsics";
- 002 Amendment 2 part 6b's "M7 / Protocol 016 not authorized".

Both reversals are the user's. M0 training is shelved, and its code is kept.

## 1. Question

With Component 2 frozen (DPIR: colour DRUNet with the published weights, D2), does a
network that generates H's recipe from the IMU improve restoration over the analytic H
(geometry.exposure_homographies, A2)?
- **Primary interest:** real gyro/camera mismatch (V1 and R).
- **S is not a target.** On S the analytic H is exact by construction (A2), so a learned
  recipe can only match or lose there. S serves only as a corrupted-gyro training and
  diagnostic set.

This is a proof of concept on existing data. Its results are development evidence, not
thesis claims.

## 2. Network (about 1 M parameters)

**Inputs**
- IMU window: B × 6 × T, T = 128, resampled on a common grid over [start − 0.2 τ_e,
  end + 0.2 τ_e] (τ_e = exposure length).
  - Channels 0–2 are gyro (rad/s) and channels 3–5 are the accelerometer (m/s²), both in
    the camera frame through the same camera_from_imu.
  - Accelerometer channels are optional, with a per-sample presence flag.
- Normalised time t ∈ [−0.2, 1.2] (0 = exposure start, 1 = exposure end).
- Camera metadata, B × 5: exposure length, focal length / width, principal point / size (2),
  aspect ratio.

**Tokenizer (user design).** For channel c at time t, with μ_c and σ_c the window statistics
of that sample and channel:

  token(c, t) = f((x − μ_c) / σ_c, μ_c, log σ_c, t) + e_c

- f is an MLP shared by all channels: 4 → 32 → 32, GELU.
- e_c is a learned channel embedding (6 × 32).
- An absent channel gets a learned "missing" token instead of f(…).
- σ_c is floored at 1e-6.
- Output: B × 6 × 128 × 32.

**Encoder:**
- merge channels and token dimension: B × 192 × 128;
- stem convolution (kernel 5) to 128 channels;
- metadata → FiLM (per-channel scale and shift);
- 6 residual blocks: dilated 1-D convolutions (kernel 5, dilations 1, 2, 4, 8, 1, 2),
  GroupNorm, GELU;
- output B × 128 × 128.

**Heads (1 × 1 convolutions):**

| Head | Output | Constraint (built in) | Initialisation |
|---|---|---|---|
| Rotation | ω̂ = ω_meas + Δω, B × 3 × 128 | Δω = 0.3 rad/s · tanh(·) | last layer zero, so Δω = 0 |
| Translation | ŵ = v / d, B × 3 × 128 | bounded so the projected drift ≤ 20 px over the exposure; 1 − τ ŵ_z ≥ 0.5 | zero |
| Exposure profile | p, B × 128 | softmax over in-exposure steps only | uniform (box) |

**Before training,** the recipe reproduces the analytic H exactly. This is tested.

## 3. Recipe → H (physics, not learned)

1. Integrate ω̂ and ŵ to rotations and positions over the 128-step grid (SO(3) exponential;
   the exact plane homography of geometry.py, n = (0, 0, 1)).
2. Sample Q poses, Q from geometry.pose_count on the **measured** gyro (not learned; odd,
   at least 9). Exposure weights are the profile resampled at those poses, then
   renormalised.
3. **Component 2 interface (fixed):** homographies Q × 3 × 3 and weights Q → MotionBlur
   (H, exact Hᵀ, valid mask) → frozen DPIR (`pnp.restore_pnp`, CG cap 300). The baseline
   and the POC differ **only** in H.

**Further constraints:**
- trajectory smoothness: a penalty on the second time-derivative of ω̂ and ŵ;
- gyro fidelity: ‖Δω‖ penalised relative to the gyro noise level;
- during training the loss mask is frozen from the analytic H of the **clean** gyro, so a
  prediction cannot shrink its own support.

## 4. Data roles (POC: existing data only)

| Role | Data | Notes |
|---|---|---|
| Train | S train, 4,917 images (002 part 2) | gyro corrupted on the fly (§5); no accelerometer, so the accelerometer is "missing" |
| Dev | S dev, 583 images | same corruption distribution, fixed seeds |
| Real-mismatch test, with GT | the 30 V1 val videos **not** in 015's G sample (Random(0) 20); zero-shot | 5 scored frames per video, drawn by random.Random(16); accelerometer present but marked missing (§9) |
| Real, no GT | GyroVD-Real (R1, 002 G2); GyroBlur-Real (scenes on disk, labelled); drone 120113 (qualitative) | R calibration per G3 is not done: the release convention is a labelled placeholder |

**Excluded:**
- the S test split;
- 015's 20 G videos and its 43 reserved V1 train videos;
- V1 test.

## 5. Training (POC)

**Corruption model** (fresh draws every sample, within A7's ranges):
- gyro white noise σ ~ U(0, 0.02) rad/s;
- bias ~ U(−0.05, 0.05) rad/s per axis;
- time offset ~ U(−5, 5) ms;
- axis error ~ U(0, 1°) about a random axis;
- scale ~ U(−3 %, 3 %).

**Curriculum:** every corruption's maximum magnitude ramps linearly from 0 to full over the
first 50 % of steps (easy to hard).

**Losses:**
1. **Forward consistency (primary):** ‖M_clean ⊙ (H_θ x_gt − y)‖₁ on 256 × 256 crops (E3
   crop rule). y is the stored blurry image with A4's RSBlur noise synthesis.
2. **Trajectory supervision (S only):** ‖ω̂ − ω_clean‖₁, with weight λ_ω fixed in the
   freeze.
3. **Regularisers** (weights fixed in the freeze): smoothness and gyro fidelity (§3).

Translation stays at zero on S, which has rotation-only blur, so its head is frozen in the
POC. The exposure-profile head is trained.

**Optimizer and budget:** Adam; the learning rate, batch size and step budget are fixed in
the freeze from a profiled smoke run (§7). No dev-based checkpoint selection: the final
checkpoint is used.

## 6. Metrics and POC criteria (fixed before any output)

**With ground truth** (S dev with corruption; V1 val's 30 videos):
- **H quality:** forward floor ratio, learned / analytic, on the frozen mask.
- **Component 2 effect:** DPIR PSNR / SSIM / LPIPS, learned H − analytic H, paired per frame.
  - On V1 the PSNR is computed with the official V1 evaluator (`gyrodvd_metrics`); the
    other two metrics on the same decoded images.
  - The bootstrap groups by gyro segment on S and by video on V1, with 10,000 draws and
    seed 0.

**Real, no ground truth:**
- R1 (002 G2) on DPIR outputs, learned H against analytic H;
- NIQE / TOPIQ on GyroBlur-Real-S, GyroDeblurNet's real-data metrics. The implementation
  and its licence are checked before use; B0 and B6 values are reported alongside.
- Diagnostics only: reblur residual, and fixed-rule visual panels.

**Reference rows on S dev:**
- analytic H from the *corrupted* gyro (what the network must beat);
- analytic H from the *clean* gyro (the upper bound).

**POC criteria (development only; no thesis claim):**
- **"POC positive on real mismatch":** V1 val DPIR PSNR gain > 0, with the one-sided 95 %
  video-bootstrap lower bound > 0.
- **"POC learns":** on S dev, the learned H's forward floor is below the corrupted-gyro
  analytic H's for ≥ 90 % of images.
- Both outcomes are reported whichever way they go.

## 7. GPU implementation requirements

The implementation must keep the accelerator busy. These are checked before any long run.

1. **Training renderer:** batched `torch.nn.functional.grid_sample` over B·Q warped copies
   (bilinear, zero padding, align_corners=True), weighted and summed in fp32. It is
   differentiable with respect to the poses, with no Python loop over poses. A test checks
   it equals `MotionBlur.forward` to 1e-5 on fixtures (identity, translation, rotation,
   borders).
2. **Batched geometry on the device:** Rodrigues/SO(3) integration vectorised over B × T in
   float32 on MPS and float64 on CUDA. A test checks it equals `exposure_homographies` to
   1e-6 px in float64.
3. **Data pipeline:**
   - a DataLoader with ≥ 4 workers and pinned memory;
   - clean gyro windows, pose counts and frozen masks precomputed once per image;
   - corruption and RSBlur synthesis done on the device in batch.
4. **Precision:** the encoder may use bf16 (CUDA) under autocast. The renderer, geometry and
   loss stay fp32, or float64 for geometry on CUDA.
5. **Evaluation:**
   - DPIR uses MotionBlur's cached stencils with a cache limit raised to the GPU's memory
     (`cache_entries`, commit `666a360`);
   - CG is in its checked mode;
   - one image at a time;
   - the peak memory and seconds per image are recorded.
6. **Profiling gate before any long run:**
   - a ≤ 5-minute smoke run on the chosen GPU records the step time, GPU utilisation
     (nvidia-smi or the torch profiler) and peak memory;
   - target utilisation ≥ 70 %;
   - below that, the bottleneck is fixed or reported before the run is proposed to the
     user.

## 8. Runs and authorisation

- Smoke tests (minutes) may run on non-dev train images and on V1 val frames outside both
  015's G sample and this protocol's 30-video test sample.
- Training and evaluation runs need the user's go-ahead, with a measured cost estimate.

## 9. Known limits of the POC

- **The accelerometer path is untrained:** S has no accelerometer. It is marked missing at
  V1 evaluation, rather than fed to an untrained branch.
- **Translation is untrained** (S is rotation-only).
- **The corruption model is ours,** so the network learns to undo our error model. The V1
  zero-shot test is what checks whether that transfers to real mismatch.
- These three limits are what a later V1 train download would address (a separate
  decision).
