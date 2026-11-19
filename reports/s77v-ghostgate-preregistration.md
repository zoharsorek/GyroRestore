# §77v pre-registration: does the residual carry the ghost? (gate for an in-loop refiner, 19 Nov 2026)

Committed before any cited output. Mechanics smokes on 2 crops (scratchpad, never cited): the first on CPU, then on MPS after the split fix (user, 19 Nov: smokes on MPS by default).

**User (19 Nov):** "taking GDN as refiner is rediculous... we should also think carefuly what is the input of the refiner, and what it outputs. We've seen that at the first restorer step we already get the ghosting, so maybe it should be injected back to the denoiser with high penalty?"

**Context:**
- §77t (GDN-capacity compensator) was terminated by the user with no evaluation (T-D2). It gives no evidence for or against a residual-fed refiner.
- This gate is the only evidence before an in-loop refiner ("D") is designed or trained.

**Auditor (19 Nov), structural point:** after a converged CG step, H′ᵀM(y − H′z₁) = ρ₁(z₁ − z₀), so the back-projected residual adds nothing beyond the iterate. Any refiner input must be the y-space residual r = M(y − H′z). The gate tests this as well.

## Question

At stage 1 of the §77p chain, under a wrong H′, does the y-space residual r₁ predict the ghost e₁ = v₁ − x beyond what the iterate z₁ already predicts?

## Method

- **Crops:** the 51 §77o-b crops at 384². Render, blind σ, mask (support ∧ ¬light_y) and §77p model are the same as §77t and §77u.
  - Input p (Y with the §77r eval perturbation H′) is the test.
  - Input 0 (Y, exact H) is a reference only: its ghosts come from the null band (§71), and r ≈ 0 is expected.
- **Stage 1, replicated exactly:**
  - z₁ = the CG solve (stage-1 ρ, `cg_steps`, from z₀ = y);
  - v₁ = DRUNet(z₁) at the stage-1 σ;
  - r₁ = M(y − H′z₁);
  - b₁ = H′ᵀ r₁.
  - All maps are linear-light luma (channel mean).
- **Fit:** a ridge linear filter (ridge 1e-3 × mean Gram diagonal), one (2R+1)² kernel per predictor plus a bias. Fitted on the even cells of a 32-pixel checkerboard and scored by held-out R² on the odd cells, over the scope (the §68 score mask ∧ M). Changed from top/bottom halves after the mechanics smoke: content shift between the halves gave held-out R² of −1.9 even for the iterate alone, on one of two smoke crops; no rule or threshold was changed.
  - **Window, fixed before the data:** R = min(12, max(2, ⌈blur length⌉)), with the blur length of the exact H from `s74_diag.blur_direction`.
- **Predictor sets:**
  - **z:** [z₁] (what the chain already has);
  - **zr:** [z₁, r₁];
  - **zb:** [z₁, b₁];
  - **zr_sh:** [z₁, r₁ of the next crop in list order], a fixed-derangement shuffled control.
- **Measures:** ΔR²_r = R²(zr) − R²(z), ΔR²_b likewise, and ΔR²_sh = R²(zr_sh) − R²(z).

## Rule (fixed now; input p, stage 1)

**ALIVE** (the residual carries ghost information that the iterate lacks) only if both hold:
1. the median ΔR²_r ≥ 0.10;
2. ΔR²_r > the 90th percentile of ΔR²_sh on ≥ 36 of the 51 crops (70%).

**Otherwise DEAD:** an in-loop refiner fed r would have no ghost information to learn from, and D is not built.

**Reported, descriptive:**
- ΔR²_b (prediction: ≈ 0, per the auditor's identity);
- input 0;
- the same fit on the final x_phys with its residual (stage "f");
- per-crop σ and R.

## Cost and outputs

- Inference only. Device and location (Mac or VM) are per the user's decision. On the Mac, the smoke's timing gives the cost; on the VM, a T4/L4 smoke comes first, then a go request with expected and worst cost.
- **Script:** `examples/s77v_ghostgate.py`.
- **Outputs:** SSD `benchmarks/s77v-ghostgate/` (rows.jsonl, claims.json, sha256 sidecars).
