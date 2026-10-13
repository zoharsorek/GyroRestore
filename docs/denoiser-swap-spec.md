# Denoiser swap: Restormer in place of DRUNet (frozen weights), spec for audit

**Status: DRAFT, 13 Oct 2026. User: "lets try using another denoiser then..", after the
decision not to fine-tune the denoiser.**

## Question

With frozen published weights, does replacing DRUNet with Restormer as the prior in the same
unrolled HQS improve S dev restoration? The HQS is untrained 018 M0: floor3, 8 iterations,
CG 10, DPIR schedule.

## Why Restormer

- **Literature reviewer's ranking:** of the licensed options, it is the strongest Gaussian
  colour denoiser.
  - CBSD68 σ50: 28.60 vs DRUNet 28.51.
  - Urban100 σ50: 30.02 vs DRUNet 29.61.
- **Licence:** MIT.
- **Weights:** official GitHub release (swz30/Restormer), pinned at commit `68dc6ac`.
- **Code:** the architecture is vendored, with `einops.rearrange` replaced by an equivalent
  reshape and permute. The modification is recorded in ORIGIN.json.
- **Not chosen:**
  - SCUNet: needs timm and einops.
  - Xformer: no licence.
  - SwinIR: 26× DRUNet's per-call cost.
- **Expected gain:** −0.3 to +0.2 dB (literature reviewer). No published DPIR-style swap
  beats DRUNet by more than about 0.2 dB.

## Variants (each replaces DRUNet in every one of the 8 iterations)

1. **R-blind:** `gaussian_color_denoising_blind.pth`, trained on σ ∈ [0, 50]/255. It ignores
   the schedule's σ_k.
2. **R-scale** (replaces R-snap, auditor). It uses the σ15 model with denoiser scaling
   (Xu, Sun, Liu, Wohlberg, Kamilov 2020): z = D₁₅(μx)/μ, μ = 15/(255 σ_k) clamped to
   [0.3, 3]. R-snap was dropped because it is structurally flawed: floor3 snaps every late
   stage to σ15, about 2× over-smoothing where detail is recovered.

Both variants are fixed a priori. SwinIR (same fixed-σ issue, R-scale applies) is the
fallback only if Restormer drops.

## Comparator and measurement

- **Comparator:** DRUNet plain on the same cases, same device. MPS reference: 19.118 dB on
  the 8 cases.
- **Cases:**
  - stage 1: the 8 S0(a)-first dev cases;
  - stage 2: the 150 subset.
  - Both use the S0(a) synthesis and the official byte PSNR/SSIM.
- **Reported:** per variant Δ = variant − DRUNet, paired, plus the per-region Δ and seconds
  per case.
- **Stage 1 (MPS, free; three-way rule, auditor).** With a per-case SD of about 0.5 dB,
  8 cases can justify going ahead but not dropping.
  - **Go to stage 2:** Δ ≥ +0.3 dB and at least 6 of 8 better.
  - **Drop** (a negative result): Δ < 0.
  - **Extend:** if 0 ≤ Δ < 0.3, extend free on MPS to 24 cases (the next 16 of the 150 in
    file order), then apply the same go/drop thresholds once; below +0.3 at 24, drop.
  - Seconds per frame are measured. Stage 2 is priced from a 2-frame L4 timing, not
    extrapolated.
- **Stage 2 (GPU):** priced from stage 1's measured s/case on L4 after a short smoke, then
  the user's go. Its criterion: Δ ≥ +0.3 dB with the bootstrap 95 % lower bound > 0 on the
  150.

## Local tests (before stage 1)

- **T1:** the vendored arch with released weights loads strictly (missing or unexpected keys
  fail).
- **T2:** the reshape adaptation equals the reference rearrange semantics. A unit test checks
  the reshape against an explicit index permutation on a random tensor.
- **T3:** denoising sanity on a clean crop plus Gaussian noise σ = 25/255: the output PSNR
  beats the noisy input by more than 5 dB for each model. This catches wrong normalisation
  and wrong config (BiasFree LayerNorm).
- **T4:** full frame 720×1280 runs on MPS within memory (24 GB Mac); if not, 256² tiles with
  32 px overlap, recorded as an adaptation.
- **T5:** R-scale's μ for σ_k in {49, 30, 20, 12, 7.65}/255, including the clamp.
- **T6:** on a σ = 7.65/255 synthetic patch, R-scale beats the plain σ15 model.

## Scope notes

- **Domain:** Restormer and DRUNet were both trained on sRGB, and the S inputs are equally
  off-domain for both, so the comparison is fair.
- **Order:** the A6 σ arm waits for this result. A learned σ is denoiser-specific, so it runs
  on the winning denoiser.

- On S0(a) the clean-input gap to B6 is −4.5 dB. Its region split is about 0.41 interior,
  0.08 borders and 0.51 lights. A prior swap can only act on the interior share; lights and
  borders depend on the data term.
- Recorded in docs/licensing.md before use.
