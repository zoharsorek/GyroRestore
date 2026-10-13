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
   whose σ is nearest σ_k in log scale.
   - **R-scale was dropped by local test T6** (13 Oct). Denoiser scaling D₁₅(μx)/μ breaks
     Restormer, which is not scale-equivariant. On three 128² S crops at σ = 7.65/255:
     scaled 24.7 / 29.2 / 28.0 dB vs plain σ15 43.2 / 38.1 / 41.2, against the noisy input at
     30.4. A mean-centred scaling also failed (30.9 / 28.1 / 26.8).
   - The over-smoothing concern does not hold: the plain σ15 model at 7.65/255 noise equals
     the blind model (43.2 vs 43.3, 38.1 vs 38.0, 41.2 vs 41.2). Revised T6 asserts this.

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
- **T5:** the snap choice for σ_k in {49, 36, 30, 20, 19, 12, 7.65}/255.
- **T6 (revised):** at σ = 7.65/255 the σ15 model improves the input by more than 5 dB and
  is within 0.5 dB of the blind model.
- All pass (`tests/test_restormer.py`, 8 tests).

## Scope notes

- **Domain:** Restormer and DRUNet were both trained on sRGB, and the S inputs are equally
  off-domain for both, so the comparison is fair.
- **Order:** the A6 σ arm waits for this result. A learned σ is denoiser-specific, so it runs
  on the winning denoiser.

- On S0(a) the clean-input gap to B6 is −4.5 dB. Its region split is about 0.41 interior,
  0.08 borders and 0.51 lights. A prior swap can only act on the interior share; lights and
  borders depend on the data term.
- Recorded in docs/licensing.md before use.

## Result (13 Oct): screened out on a single case (id 14) plus cost; not a full stage-1 test

On MPS, untrained 018 M0, the same synthesis and metrics (`reports/denoiser-swap/`):

| prior | PSNR | Δ PSNR | Δ SSIM | Δ support | Δ border | Δ light | s/case |
|---|---|---|---|---|---|---|---|
| DRUNet | 22.388 | — | — | — | — | — | 22 |
| R-blind | 20.766 | −1.62 | −0.112 | −1.69 | −1.42 | −0.42 | 390 (18×) |
| R-snap | 20.567 | −1.82 | −0.159 | −2.04 | −0.70 | −0.18 | 626 (28×) |

- **The 8-case run was lost.** It was stopped at 44 min (too long for a local run, auditor
  15:42), and its output was lost to a pipe buffer. The script now appends each case's row to
  `<out>.rows.jsonl` as it finishes.
- **Both variants are far below DRUNet:** about 3× the typical per-case SD, at 18–28× the
  compute.
- **Decision (auditor-agreed rule):** the swap is dropped. The door stays open for a cheaper
  σ-conditional prior. SwinIR (the fallback) is not tried: it has the same fixed-σ issue and
  costs more.
- **Reading:** as a plug-and-play prior on HQS iterates (deconvolution artefacts rather than
  Gaussian noise), Restormer's published weights do worse than DRUNet's continuous σ-map
  control.
- **Next:** the A6 σ arm runs on DRUNet; its hold is lifted.
