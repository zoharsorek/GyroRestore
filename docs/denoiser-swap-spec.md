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
2. **R-snap:** `gaussian_color_denoising_sigma{15,25,50}.pth`. Iteration k uses the model
   whose σ is nearest σ_k in log scale. The schedule runs 49 → max(σ_y, 7.65)/255, so the
   last iterations use σ15 and are expected to over-smooth.

## Comparator and measurement

- **Comparator:** DRUNet plain on the same cases, same device. MPS reference: 19.118 dB on
  the 8 cases.
- **Cases:**
  - stage 1: the 8 S0(a)-first dev cases;
  - stage 2: the 150 subset.
  - Both use the S0(a) synthesis and the official byte PSNR/SSIM.
- **Reported:** per variant Δ = variant − DRUNet, paired, plus the per-region Δ and seconds
  per case.
- **Stage 1 (MPS, free):**
  - Go to stage 2 if a variant has Δ ≥ +0.3 dB with at least 6 of 8 cases better.
  - Otherwise the swap is dropped, recorded as a negative result.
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
- **T5:** the wrapper picks the right snap model for σ_k in {49, 30, 20, 12, 8}/255.

## Scope notes

- On S0(a) the clean-input gap to B6 is −4.5 dB. Its region split is about 0.41 interior,
  0.08 borders and 0.51 lights. A prior swap can only act on the interior share; lights and
  borders depend on the data term.
- Recorded in docs/licensing.md before use.
