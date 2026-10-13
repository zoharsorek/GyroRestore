# 019 draft: hypernetworks for H's recipe and the solver's fixed parameters

**Status: DRAFT for audit, 13 Oct 2026. Nothing frozen, nothing implemented beyond 016 and 018.**

## 0. Request (user, 13 Oct 2026)

"I'd like to do both:
1. hypernetwork that generated H's recipe
2. hypernetwork that generated sigma (or any other fixed parameter consumed by the denoiser
   or solver)"

## 1. What exists

- **016 RecipeNet** (`src/gyrorestore/recipe.py`; frozen protocol, implemented, never trained):
  - input: the IMU window B × 6 × 128 plus camera metadata (FiLM);
  - output: a bounded gyro correction Δω(t), integrated by the same physics as the analytic
    H, with a zero-initialised head, so it starts at the analytic H;
  - IMU only. The image input is a planned later stage that needs a 016 amendment.
- **018 context MLP** (`src/gyrorestore/unrolled.py`):
  - input: noise context (log base σ, log a, log b), clipped to the training range;
  - output: per-stage factors on (ρ, σ), bounded to [0.5, 2] and initialised at identity;
  - this is already hypernetwork 2, restricted to (ρ, σ). The σ arm of the pending 018 2×2
    measures it alone.

## 2. Proposed pipeline

y, IMU, metadata → **RecipeNet** → H → unrolled HQS (8 iterations, CG 10, DRUNet) → x̂.
The **ParamNet** (generalising the 018 MLP) feeds every fixed number the solver consumes.

**ParamNet outputs**, each bounded and starting at today's value:
- the per-stage denoiser σ_k (today: the DPIR schedule from floor3 σ);
- the per-stage HQS penalty ρ_k;
- the σ floor (today 7.65/255);
- a data-term weight on near-saturated pixels (today: a hard sat_mask cut). Its test-time
  input is the observed intensity, never the oracle mask.
- CG steps and the iteration count stay fixed: they are discrete, and 018 found CG 10 acts
  as a regulariser.

**ParamNet inputs:**
- the noise context;
- the blind σ;
- saturated fraction and exposure length;
- **optionally** RecipeNet's output magnitude (the size of the H correction), so σ can widen
  when H is uncertain.

**Training:**
- end to end through the unroll, full-frame MSE, on S train with the protocol's gyro
  corruption (016 §5 kinds);
- DRUNet frozen or trained, following the 018 2×2's answer;
- no real data.

## 3. Evaluation design

- A 2 × 2 with DRUNet held fixed: RecipeNet on/off × ParamNet on/off.
- Each arm on S dev (150 subset), and on V1 for the like-for-like frames. R/real comes later,
  NR metrics only.
- Per region (support / border / light), as in the 13 Oct decomposition.

## 4. Known risks and questions for the auditor

1. **S cannot reward RecipeNet.** The analytic H from the released gyro is exact on S by
   construction (016 §1), so on the S test RecipeNet can only match or lose. Its gain has to
   show on V1/R. Is V1 (GyroVD-Syn) mismatched enough for a gain to be measurable?
2. **Observability.** The auditor's 016 finding: zero-mean corruption is largely unobservable
   from the IMU alone. Should the image embedding (the 016 FiLM point) be in the first
   version, rather than a later stage?
3. **Confounding.** ParamNet can absorb H error by inflating σ, i.e. blurring the error away.
   Does the 2 × 2 with frozen DRUNet separate the two well enough? Should the
   RecipeNet-magnitude input be dropped to keep the arms independent?
4. **Sequencing.** Run the pending 018 2×2 first, since it answers the σ-only and the DRUNet
   question, then build 019 on its winner? Or fold it in?
5. **Cost.** RecipeNet adds a differentiable render per sample (`grid_sample`, no MPS
   backward, so the local smoke runs on CPU). Rate unmeasured. Budget the smoke before
   pricing.
6. **Scale.** The 13 Oct region decomposition puts 74 % of the noisy S gap in the interior
   (the prior and σ), 21 % in lights and 4 % in borders. ParamNet targets the first two;
   RecipeNet targets none of them on S.
