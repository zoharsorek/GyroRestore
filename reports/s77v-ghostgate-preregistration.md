# §77v pre-registration: does the residual carry the gyro ghost? (gate for an in-loop refiner, 19 Nov 2026)

Committed before any cited output.
- **Mechanics smokes** (2 crops, cases 4923 and 1471; scratchpad; never cited): the first on CPU, the rest on MPS (user, 19 Nov: smokes on MPS by default).
- **Stride (auditor B2):** stride 2 is kept because the positive control passes there. In the 2-crop MPS smoke after B1–B3, ΔR²_q was 0.77 and 0.48, both ≥ 0.10. Only zq was reported from that smoke, as the auditor required.
- **Thresholds:** the rule's thresholds (median ≥ 0.10; ≥ 70% of crops above the shuffled p90) were written into the script before the first smoke ran, and were never changed after any smoke output.
- **Revision:** the first draft (4ff266d) was revised before any run, on auditor fixes A1–A3 below.

**User (19 Nov):** "taking GDN as refiner is rediculous... we should also think carefuly what is the input of the refiner, and what it outputs. We've seen that at the first restorer step we already get the ghosting, so maybe it should be injected back to the denoiser with high penalty?"

**Context:**
- §77t (GDN-capacity compensator) was terminated by the user with no evaluation (T-D2). It gives no evidence for or against a residual-fed refiner.
- This gate is the only evidence before an in-loop refiner ("D") is designed or trained.

**Auditor (19 Nov), structural point:** after a converged CG step, H′ᵀM(y − H′z₁) = ρ₁(z₁ − z₀), so the back-projected residual adds nothing beyond the iterate. A refiner input must be the y-space residual r = M(y − H′z). The gate reports both. If ΔR²_b ≈ ΔR²_r, the identity does not hold at our CG settings, and that is stated.

## Question

At stage 1 of the §77p chain, under a wrong H′, does the y-space residual r₁ linearly predict the H′-induced part of the output (the gyro ghost) beyond what the iterate z₁ already predicts?

## Method

**Crops:** the 51 §77o-b crops at 384², input p: Y with the §77r eval perturbation H′. Render, blind σ, mask (support ∧ supp H′ ∧ ¬light_y) and §77p model are the same as §77t and §77u.

**Stage 1, replicated exactly, twice, on the same y, mask and σ:**
- **Under H′:**
  - z₁ = the CG solve (stage-1 ρ, `cg_steps`, from z₀ = y);
  - v₁ = DRUNet(z₁) at the stage-1 σ;
  - r₁ = M(y − H′z₁);
  - b₁ = H′ᵀr₁.
- **Under the exact H:** v₁ʰ.

**Targets** (luma maps; all maps are linear-light luma, the channel mean):
- **Primary target (auditor A1, attainability):** d₁ = v₁ − v₁ʰ, the H′-induced part of the stage-1 output.
- **Descriptive:** e₁ = v₁ − x. It mixes the echo with noise residual, null-band loss and denoiser bias.
- Reported per crop: var(d₁)/var(e₁) over the scope.

**Fit:** a ridge linear filter per predictor plus a bias.
- **Ridge (auditor B1):** chosen per crop and predictor set from {1e-3, 1e-2, 1e-1, 1} × the mean Gram diagonal, by 2-fold CV inside the even (fit) cells, split by cell-row parity. The odd (test) cells never enter the fit or the choice.
- **Taps:** every pixel to ±6 px, then every 2nd pixel out to ±R, per axis.
- **R per crop (auditor A2), fixed before the data:** R = min(24, max(2, ⌈D⌉)), where D is the max pixel distance between where H′ and H send the same point (17 × 17 grid over the crop, all poses).
- **Pixels:** the scope (the §68 score mask ∧ M), taken at stride 2. Fitted on the even cells of a 32-px checkerboard and scored by held-out R² on the odd cells.
- The checkerboard replaced top/bottom halves after the first mechanics smoke: content shift between halves gave a held-out R² of −1.9 for z₁ alone. No rule or threshold was changed.

**Predictor sets:**
- **z:** [z₁];
- **zr:** [z₁, r₁];
- **zb:** [z₁, b₁];
- **zr_sh:** [z₁, r₁ of the next crop in list order], a fixed-derangement shuffled control.
- **zq (auditor B3, positive control for sensitivity):** [z₁, q] with q = d₁ + Gaussian noise of std = std(d₁) over the scope (SNR 1), seeded by the case id. Same taps and fit.

**Measures:** ΔR²_r = R²(zr) − R²(z); ΔR²_b, ΔR²_sh and ΔR²_q likewise.

## Rule (fixed; primary target d₁)

**ALIVE** only if both hold:
1. the median ΔR²_r ≥ 0.10;
2. ΔR²_r > the 90th percentile of ΔR²_sh on ≥ 36 of the 51 crops.

**INSENSITIVE** (auditor B3), if not ALIVE and the positive control clears ΔR²_q ≥ 0.10 on fewer than 36 of the 51 crops. The fit could not have detected a signal, so nothing is concluded about r₁.

**Otherwise DEAD.** Wording (auditor A3): "r₁ carries no LINEARLY recoverable H′-ghost information within the window". A linear filter is a lower bound on what a nonlinear network could extract. Whether D is then dropped is the user's decision, given this evidence.

**Sensitivity line:** the same verdict without the two smoke crops (4923, 1471), on 49 crops with ≥ 35 above.

**Descriptive:**
- the same fits on e₁;
- ΔR²_b;
- per-crop σ, D, R and var(d₁)/var(e₁).

## Cost and outputs

- **Cost:** inference only, about 10 min on MPS for 51 crops (smoke: ~4 s preparation plus ~4 s fitting per crop). Location (Mac or VM) is per the user's decision.
- **Script:** `examples/s77v_ghostgate.py`.
- **Outputs:** SSD `benchmarks/s77v-ghostgate/` (rows.jsonl, claims.json, sha256 sidecars).

## Status (19 Nov): PARKED by the user, never run

The user replaced this gate with a better-aimed question: the non-gyro distortions δ = y_GDN-recipe − H·x under the exact gyro (§77w). No full run happened. The only outputs were the scratchpad mechanics smokes, never cited.
