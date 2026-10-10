# Protocol 016: learned H-recipe network, proof of concept

**Status: FROZEN, 10 October 2026 (tag `freeze-016`), after the auditor's reviews. Nothing
trained, nothing implemented.** Optimizer numbers come in one dated pre-run amendment, under
the rules of §5.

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
- **IMU-only POC (option D),** after the auditor showed that random zero-mean corruption is
  largely unobservable from the IMU alone: "I think the curriculum should maybe include also
  injecting the images, but lets start without."
  - Image injection is a planned later curriculum stage. It needs a 016 amendment before it
    is added.
  - The image embedding would enter at the FiLM conditioning point (§2). The amendment would
    change the input, not the renderer or the Component 2 interface.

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
- IMU window: B × 6 × T, T = 128, linearly resampled from the **full** IMU stream (not
  S's 11-sample window) on a common grid over [start − 0.2 τ_e, end + 0.2 τ_e]
  (τ_e = exposure length; 0.2 τ_e ≈ 10 ms on S, which covers the ±5 ms t_d range).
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
| Rotation | ω̂ = ω_meas + Δω, B × 3 × 128 | Δω = 0.65 rad/s · tanh(·) (see below) | last layer zero, so Δω = 0 |
| Translation | ŵ = v / d, B × 3 × 128 | bounded so the projected drift ≤ 20 px over the exposure; 1 − τ ŵ_z ≥ 0.5 | zero; **frozen in the POC** (S is rotation-only) |
| Exposure profile | p, B × 128 | softmax over in-exposure steps only | box; **frozen in the POC** (see below) |

- **Δω bound** = 1.5 × (bias 0.05 + noise 0.02 + (scale 3 % + sin 1°) × p99|ω|
  + t_d 5 ms × p99|ω̇|), with p99|ω| = 1.064 rad/s and p99|ω̇| = 62.5 rad/s² measured on S
  train's 4,917 windows. This gives 0.649 rad/s, rounded to 0.65.
- **Why the profile is frozen:** H = Σ_j p_j S(R(τ_j)) is unchanged by any monotone time warp
  of ω̂ paired with a compensating profile. That is an exact gauge freedom under the forward
  loss, and S's box synthesis needs no profile.
- The bounded skip prevents time reversal wherever |ω| > Δω_max / 2. Elsewhere a reversal
  changes H negligibly.
- No image branch (YAGNI).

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
| Smoke video | V1 val 0420/VID_20250420_155853, already used by 015's G smoke | smoke runs only; never scored |
| Real-mismatch test, with GT | the remaining **29** V1 val videos (the 50 val videos minus G's 20 minus the smoke video); zero-shot | 5 scored frames per video, drawn by random.Random(16); accelerometer present but marked missing (§9); labelled **within-day** (002 part 1 B2) |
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

**Loss** (terms normalised to comparable scales):

  L = L_fwd / 0.01 + L_ω / 0.02 + 0.1 · L_fid + 0.01 · L_smooth

- **L_fwd:** mean |M_clean ⊙ (H_θ x_gt − y)| on 256 × 256 crops (E3 crop rule). y is the
  stored blurry image with A4's RSBlur noise synthesis.
- **L_ω** (S only): mean |ω̂ − ω_clean|, with ω_clean the clean samples linearly
  interpolated (the analytic H's own convention).
- **L_fid:** mean (Δω / 0.02)², the gyro noise level.
- **L_smooth:** mean squared second difference of ω̂ on the 128-step grid, in (rad/s)².

**Known biases, stated in advance:**
- **Generator mismatch.** S's blur was synthesised by the release's interpolation of the gyro
  (cubic spline per the paper; the released code interpolates linearly, and neither matches
  our piecewise-linear SO(3) path exactly: floor ratio 0.743, PROGRESS). L_fwd therefore
  partly rewards learning S's generator, which will not transfer. L_ω pins the analytic
  convention.
- **Moving objects.** S's pasted moving objects are not masked, so their forward residual is
  irreducible.

Translation and the exposure profile are frozen in the POC (§2). Only Δω is trained.

**Optimizer and budget:** Adam. The learning rate, warm-up, batch size, crops per image,
ramp length and step budget are fixed in **one dated pre-run 016 amendment**, under these
rules:
- they are chosen only from the §7 smoke on non-dev S **train** images: timing, utilisation,
  memory, and the train-crop loss trend;
- no S-dev, V1 or R output exists when they are set;
- the learning-rate candidates are fixed now: {3e-4, 1e-3}, with a 200-step linear warm-up.
  The choice is the largest learning rate whose train loss is finite and non-increasing over
  the smoke.
- No dev-based checkpoint selection: the final checkpoint is used.

**Dev corruption seeds:** each S dev image's corruption draws use seed = its image ID.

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

**POC criteria (development only; outside 002's Holm family; no thesis claim):**
- **"POC learns", reported per corruption type.** On S dev, each corruption type is applied
  **alone** at its full range: white noise, bias, t_d, axis, scale. For each type, report the
  learned H's forward floor and DPIR PSNR against the corrupted-gyro analytic H, and the share
  of images improved. "Learns" for a type means the floor improves on ≥ 90 % of images.
  - This table shows which errors are observable from the IMU alone.
  - It is the baseline that the later image-injection stage must beat.
  - Passing on white noise alone is denoising, and is reported as such.
- **"POC positive on real mismatch":** V1 DPIR PSNR gain > 0 with the one-sided 95 %
  video-bootstrap lower bound > 0.
  - **Expected outcome, stated in advance:** IMU-only, with zero-mean training corruption, the
    expected V1 gain is ≈ 0 for device-systematic errors (timestamp, axis constants) and for
    translation and rolling-shutter mismatch.
  - A null V1 result is therefore the expected POC finding for those error types, not an
    implementation failure.
- Both outcomes are reported whichever way they go.
- **NIQE / TOPIQ** use `pyiqa==0.1.16` (IQA-PyTorch, PolyForm Noncommercial 1.0.0; academic
  noncommercial use, pending the user's confirmation that the use is academic and
  noncommercial; otherwise a permissively licensed NIQE replaces it and TOPIQ is dropped;
  isolated, not bundled), with its default NIQE and TOPIQ-NR (KonIQ)
  weights, matching GyroDeblurNet's reported setting. Hashes are recorded at first use.

## 7. GPU implementation requirements

The implementation must keep the accelerator busy. These are checked before any long run.

1. **Training renderer:** batched `torch.nn.functional.grid_sample` over B·Q warped copies
   (bilinear, zero padding, align_corners=True, grid g = 2u / (W − 1) − 1 in (x, y) order),
   weighted and summed in fp32. It is differentiable with respect to the poses, with no
   Python loop over poses.
   - A test checks it equals `MotionBlur.forward` to 1e-5 on fixtures: identity, translation,
     rotation, exact borders.
   - Points behind the camera (z ≤ 1e-8) get out-of-range grid values (2.0), never NaN.
   - The frozen mask is applied after the weighted sum.
   - Homographies are formed in fp64 on CUDA and cast to fp32 only for the grid.
   - **MPS:** the test runs with `PYTORCH_ENABLE_MPS_FALLBACK` unset, so a CPU fallback of
     the grid_sample backward would error rather than run silently.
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

- Smoke tests (minutes) may run on non-dev train images and on the declared smoke video
  (§4) only.
- Training and evaluation runs need the user's go-ahead, with a measured cost estimate.

## 9. Known limits of the POC

- **The accelerometer path is untrained:** S has no accelerometer. It is marked missing at
  V1 evaluation, rather than fed to an untrained branch.
- **Translation is untrained** (S is rotation-only).
- **The corruption model is ours,** so the network learns to undo our error model. The V1
  zero-shot test is what checks whether that transfers to real mismatch.
- These three limits are what a later V1 train download would address (a separate
  decision).

## Amendment 1 (10 October 2026, before any implementation output)

**pyiqa licence:** the user confirmed "academic noncommercial". §6's NIQE / TOPIQ therefore
use `pyiqa==0.1.16` as written; the permissive-NIQE fallback is not needed.
