# §77y pre-registration: penalised Richardson–Lucy, the faithful swap of CG in current8 (19 Nov 2026)

Committed before any cited output.
- **Mechanics smoke:** MPS, 2 crops, scratchpad, never cited. It checked only the run, its speed (≈ 88 s per crop) and the convergence: stage iterations from ≈ 340 down to ≈ 35, none at the cap.
- **Unit test:** `tests/test_s77y_prl.py` checks three limits:
  - β → 0 gives plain RL's fixed point;
  - pixels with no data return the denoiser output;
  - the identity-H closed form.

**User (19 Nov):**
- "why not mimicing the way we use CG+DRUNet, but swapping CG with RL? it isnt common to give RL num of iteration, and convergence threshold so it stops when it converges?"
- "yes please. from what I see visually, RL gives less noisy results, which is preferable over CG".

**Why §77x was not that test.** Plain RL from v with a fixed iteration count has no ρ coupling to the denoiser output. Run to convergence, it goes to the unregularised maximum-likelihood solution and amplifies noise. In §77x the iteration count acted as the regulariser: n40 scored 12 dB below n5. The user's visual preference for RL's lower noise is recorded as stated. In §77x's aggregate the RL − C8 gain did not track σ (auditor, descriptive).

## Method

Per DPIR stage k, current8's CG solves min_z ½‖M(y − Hz)‖² + (ρ_k/2)‖z − v‖² to convergence (rtol 1e-6).

**PRL** solves the same prox with the Poisson data term at matched curvature:

  min_{z ≥ 0} (1/s) Σ_M [Hz − y log Hz] + (β_k/2)‖z − v‖²

- **Weights:** β_k = ρ_k/σ² (the CG objective divided by σ²); s = σ²/ȳ, where ȳ is the mean masked y.
- **The ρ_k, σ_k levels** are DPIR's (`pnp.schedule(σ, 8)`), the same as current8. No new or tuned parameters.
- **Solver:** penalised EM (De Pierro 1995). With a = HᵀM1 and e = Hᵀ(My/Hz_t), each pixel takes the positive root of β z² + (a/s − β v) z − z_t e/s = 0, in the cancellation-free form.
  - It starts from z = v.
  - It stops when ‖Δz‖/‖z‖ < 1e-4, or at 500 iterations; stages at the cap are counted and reported.
- **Pixels without data** (a = 0) return v, as CG does. So no coverage threshold is needed (§77x's 0.1 × max cut is not used).
- **Shared with C8:** the off-the-shelf color DRUNet (sha-checked), blind σ floored at 0.005, mask support ∧ ¬light_y, starting at y.

## Evaluation

The 51 §77o-b crops, input 0 (the GDN render, exact H).

**Arms:**
- **C8:** CG + pretrained DRUNet (current8);
- **PRL:** penalised RL + the same DRUNet;
- **RL5:** §77x's plain RL with 5 steps per stage, for reference;
- **GDN:** on the field of H, context only (it has seen these crops).

**Primary:** PRL − C8, display PSNR, cluster bootstrap CI over the 11 groups, wins out of 51.
- **PRL is the better data step** (with the pretrained DRUNet): CI low > 0.
- **CG is better:** CI high < 0.
- **Otherwise:** no difference shown.

**Preregistered secondaries,** descriptive, following the auditor's §77x checks:
- the PRL − C8 split at the median blind σ (if the Poisson data term is the reason, the gain should sit in the higher-σ half);
- the median echo per arm, and the count of crops where PRL's echo < C8's (the user's ghosting concern);
- PRL iteration counts, max and number of stages at the cap.

**Visual:** a labelled page (not blind), lossless: sharp | y (GDN recipe) | CG + pretrained | PRL + pretrained | plain RL ×5 (§77x) | GDN. The user has seen all 51 crops' C8 and GDN images in §77x, so there is no unseen-crop sensitivity line.

**Caveat:** the PG noise is Poissonian in camera RAW. After the CCM/white-balance round trip and clipping it is not pure Poisson in linear-RGB y. The curvature match uses one global s.

## Next step, decided now

- **If PRL − C8 has CI low > 0:** an RL-unrolled chain with the DRUNet fine-tuned inside it (the §77p recipe with PRL in place of CG), on the VM. It needs a quote and its own prereg, and would then be compared with §77p.
- **If only the user's visual preference favours PRL:** the go request says so and offers the blind pairwise check first (as §77x X1).

## Cost and outputs

- **Cost:** MPS inference, ≈ 88 s per crop, ≈ 75 min.
- **Script:** `examples/s77y_prl.py`.
- **Outputs:** SSD `benchmarks/s77y-prl/`: rows.jsonl, claims.json, images/ (with sidecars) and images/index.html.

## Amendment Y1 (19 Nov, during the run, before any output was read): auditor

- **Known bias, stated in the readout:** the per-pixel Poisson data weight is ∝ ȳ/Hz, about 1/Hz relative to CG.
  - Dark pixels get more trust than under CG, bright ones less.
  - Real PG noise has a read-noise floor, so in shadows pure Poisson over-trusts y and can amplify noise there, while bright regions come out softer.
  - The exact fix (a shifted Poisson with b = read/shot) needs a blind read-noise estimate we do not have, so the run is kept as preregistered.
- **Descriptive split added:** PRL − C8 at the median of the crop's masked mean ȳ (dark vs bright), next to the σ split. It is computed after the run from the deterministic inputs: the render and blind mask, no restore.
- **Convergence diagnostic** (not logged by the running job): after the run, on the first 5 eval crops in processing order, PRL is re-run and every stage's relative KKT residual at stop is logged: ‖a/s − e·z_t/(s·z) + β(z − v)‖ / (‖β(z − v)‖ + ε).
  - If the median on late stages (5–8) exceeds 1e-2, the readout says "PRL not converged at TOL 1e-4".
  - This is descriptive and does not change the primary.

## Amendment Y2 (19 Nov, before any R20 output): R20 visual comparison

- **User:** "can we run this also on the real small testset we use for our comparison? this is where we saw the ghosting clearly".
- **What runs:** the 20 R20 scenes, with §70's inputs, their H, the data_support mask and the global real σ = 0.03, the same settings as §70's current8.
- **Arms:** y, C8 (recomputed with the PRL settings), PRL, RL5 and GDN (§70's cached output).
- **Repro check:** the max |Δ| (uint8) between the recomputed C8 and §70's stored eight_tight, per scene.
- **Output:** display-encoded PNGs with sidecars and a labelled page (not blind).
- **Descriptive only:** no rating, no NR metric, no reading rule. A later decision would need the blind pairwise check (§77x X1).
- **Order:** it runs on MPS after the §77y diagnostics, one MPS job at a time; a 1-scene smoke comes first.
- **Y2 conditions (auditor, before any R20 output):**
  - Nothing (TOL, σ, schedule, arm) is tuned or chosen on R20. This is stated in the page header and in the readout.
  - **C8 repro gate:** pass if max uint8 |Δ| ≤ 1 vs eight_tight. On a fail, the page is labelled "C8 recomputed, differs from §70", and that is reported before the user views it.
  - The synthetic §77y primary and the repro/KKT diagnostics are reported to the user before the R20 page.
- **Y2 revision (user, before any R20 output):** "we already have the results of our pipeline using CG and GDN, all we need to add is RL+DURNet right?"
  - C8 on the page is §70's stored eight_tight. The repro gate recomputes C8 on the first scene only, with the same ≤ 1 uint8 threshold.
  - Added column P0B: our §77p chain's stored R20 output (`s77r-robust/r20/<scene>/p0b.png`). It uses the blind σ floored at 0.005, while C8, PRL and RL5 use §70's σ = 0.03, so it is not σ-matched; this is stated on the page.
  - Only PRL and RL5 are computed.

## Results (19 Nov, 15:08; numbers verified by the auditor, sidecars OK)

- **Repro gate:** PASS. The KKT re-run matches rows.jsonl within 1.9e-5 dB on 5 crops.
- **Convergence:** **PRL not converged at TOL 1e-4.** The median relative KKT residual over stages 5–8 is 0.56, against the 1e-2 bar. 11 of 408 stages hit the 500 cap. Caveat: the ratio is normalised by ‖β(z − v)‖, which is small when a stage moves little, so it may overstate; the verdict stands.
- **Means:** C8 21.02, PRL 22.12, RL5 21.36, GDN 24.74 (seen). Cross-run: §77p P0 = 23.65 on the same crops and input.
- **Primary:** PRL − C8 = +1.10 dB [+0.74, +1.44], 44/51. The rule is met (CI low > 0).
- **Wording (auditor):** "PRL as run (a partially solved Poisson prox, early-stopped EM from the denoiser output) beats C8 by +1.10 [+0.74, +1.44], 44/51, with a 27% lower echo median (39/51). Whether the gain comes from the Poisson likelihood or from the under-solved data step is not separated."
  - PRL is not called the better data step.
  - The dark-crop over-trust would also be masked by under-solving, so "not seen" is not evidence against it.
- **Echo median:** C8 6.9e-4, PRL 5.0e-4, RL5 6.8e-4, GDN 2.3e-4. PRL < C8 on 39/51.
- **σ split:** high σ +0.72 (19/25), low σ +1.46 (25/26).
- **ȳ split:** dark +1.49 (25/26), bright +0.69 (19/25).
- **Next:** §77z (MPS first). Arms:
  - PRLc: PRL stopped at relative KKT < 1e-2, cap 5000;
  - CGi: current8's CG with PRL's stopping rule, the inexact-solve control.
  - **Poisson credit** requires PRLc − C8 CI low > 0 AND PRLc − CGi CI low > 0. CGi ≈ PRL means the gain is regularisation by under-solving.

## R20 (Y2) run (19 Nov, 15:47): descriptive

- **Done:** 20/20 scenes.
- **C8 repro gate:** PASS on scene 002 only (the smoke scene and the first in the full run; max |Δ| = 1 uint8); not computed on the other 19.
  - The page's C8 column is §70's stored eight_tight itself, so it needs no per-scene check.
  - The gate verifies only that a recompute with the PRL settings (σ 0.03, data_support, CG 1500 / rtol 1e-6) reproduces §70's stored output, i.e. that PRL and C8 share settings. That was checked on one scene.
  - (Auditor correction; comparing the saved C8.png to eight_tight would be circular.)
- **PRL iterations:** about 200–370 at stage 1 down to about 13–38 at stage 8; none at the cap. PRL is as run, i.e. unconverged (see the synthetic KKT).
- **Visual look, 3 scenes** (033, 069, 002; centre 400², labelled, anecdotal):
  - multi-copy text echoes remain in C8 and PRL alike (033, 069);
  - PRL is slightly smoother, with fewer ripples on the car body in 002, but the echo bands remain;
  - our §77p P0B shows the same echoes plus stronger streak ringing;
  - GDN is clean on all three.
- **Point lights** (auditor, on 033): ceiling lights are about 25-px "/" streaks in y. GDN collapses them to dots; C8 and PRL leave them as reshaped streaks. Reading: "consistent with H error (point lights not collapsed)", no claim.
  - Proposed diagnostic, folded into §77s: compare the observed point-light streaks with our H's PSF (angle, length).
- **Nothing is tuned or chosen on R20.**
