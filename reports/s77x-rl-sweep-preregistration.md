# §77x pre-registration: Richardson–Lucy data step with the pretrained DRUNet, iteration sweep (19 Nov 2026)

Committed before any cited output. A mechanics smoke ran first on MPS (1 val id, 1 eval crop; scratchpad, never cited).

**User (19 Nov):**
- "general speaking, it seems like RL+pretrained DRUNet with more than 5 iterations is worth trying, as it almost doest exhibit explosions, comparing with CG+pretrained DRUNet."
- "the next table should be: sharp, y: GDN recipe, CP+pretrained DRUNet, RL (with more than 5 iterations)+pretrained DRUNet, and GDN".

**Background (§77u, stopped by the user; interim, descriptive):** on 12 crops, CG + pretrained DRUNet (current8) showed coloured noise confetti and streak ghosts. RL with 5 steps per stage + the same DRUNet showed almost no noise explosion but was under-deblurred, with rainbow fringes at the coverage border.

**Question:** with the same off-the-shelf pretrained DRUNet and DPIR schedule, is RL a better data step than CG once it gets enough iterations? This comparison has no training bias toward either solver; §77p's DRUNet was fine-tuned with CG, so it is not used here.

## Arms

- **C8:** current8, i.e. CG (1500 iterations, rtol 1e-6) + the off-the-shelf color DRUNet (sha-checked), DPIR, 8 stages. Blind σ floored at 0.005; mask support ∧ ¬light_y.
- **RL(s):** the same DRUNet, levels, σ and mask. Per stage k, s[k] masked RL steps from the previous image, starting at y.
- **Border fix,** fixed now and not tuned: RL updates only pixels whose coverage HᵀM exceeds 0.1 × its maximum; the others keep their value. §77u's near-zero threshold left rainbow fringes.
- **Schedules s:**
  - n5, n10, n20, n40 (constant per stage);
  - ramp (5, 7, 9, 12, 17, 22, 30, 40), geometric over the 8 stages, few early when the denoiser is strong and more late.

## Selection (never on the eval crops)

- **Data:** the §77p pool's 8 val ids × 4 fixed GDN-recipe draws (seed (1, case, k)), 256², exact H.
- **Score:** display PSNR on the central 160 × 160 ∧ support.
- **Choice:** RL* = the schedule with the highest mean. C8 is reported alongside.

## Evaluation

The 51 §77o-b crops, input 0 (the GDN render, exact H).

**Arms:** C8, RL* and GDN on the field of H. GDN is context only: it has seen these crops (S-train).

**Primary:** RL* − C8, display PSNR, cluster bootstrap CI over the 11 groups, wins out of 51.
- **RL is the better data step** (with the pretrained DRUNet): CI low > 0.
- **CG is better:** CI high < 0.
- **Otherwise:** no difference shown.

**Descriptive:**
- the gyro-echo covariance per arm (§76 statistic, along the exact homographies);
- RL* − C8 split by clipped fraction at its median (auditor, §77u: Poisson-likelihood credit only if the gain holds on low-clip crops);
- σ per crop.

**Visual:** a labelled page (not blind), PNGs lossless, columns per the user: sharp | y (GDN recipe) | CG + pretrained DRUNet | RL* + pretrained DRUNet | GDN.

**Caveat:** the PG noise is Poissonian in camera RAW. After the CCM/white-balance round trip and clipping it is not pure Poisson in linear-RGB y.

## Next step, decided now

If RL* beats C8 (CI low > 0) or the user prefers it visually, the next step is an RL-unrolled chain with the DRUNet fine-tuned inside it, as §77p did for CG. It would run on the VM, needs a quote and its own prereg, and would then be compared with §77p.

## Cost and outputs

- **Cost:** MPS inference.
  - select: 32 samples × (C8 + 5 RL schedules);
  - eval: 51 crops × 3 arms;
  - timed in the MPS smoke: about 27 s per val sample (select ≈ 15 min) and 21 s per eval crop (≈ 18 min), about 35 min in total.
  - No MPS fallback flag: GDN's loader refuses it, and inference needs none.
- **Script:** `examples/s77x_rl_sweep.py` (select, eval).
- **Outputs:** SSD `benchmarks/s77x-rl-sweep/`: select.json, rows.jsonl, claims.json, images/ (with sidecars) and images/index.html.

## Amendment X1 (19 Nov, during select, before the eval phase wrote any row): auditor

- **Sensitivity, unseen crops.** The user saw the images of 17 eval crops in §77u (U-D1/U-D2: 734, 745, 1431, 1471, 1477, 2462, 2698, 2705, 2763, 3787, 3807, 4174, 4296, 4319, 4487, 4923, 5130), and this hypothesis came from that view. RL* − C8 is also reported on the other 34 crops, with CI and wins. The primary stays on all 51.
- **Visual trigger.** If the user's visual preference (labelled, not blind) is the only trigger for the VM step, i.e. the CI does not favour RL, the go request says so. It then offers a short blind pairwise check first: RL* vs C8, about 12 crops plus catch items.
- **Descriptive:** the share of score-mask pixels under the 0.1 × max coverage cut, where RL keeps y while C8 deconvolves. A PSNR difference there is a border effect, not a data-step effect.
- **Mechanics:** a CPU smoke of the amended eval (3 crops, scratchpad) checked only the stats path. The MPS was busy with select (one MPS job at a time).

## Results (19 Nov, ~13:20; numbers verified by the auditor, sidecars OK)

**Selection** (val, 32 samples, display PSNR): C8 32.93; n5 **33.15**; n10 30.95; n20 25.94; n40 21.09; ramp 22.65. RL* = n5.
- More RL iterations were worse on average.
- Per sample (auditor, descriptive): n10 > n5 on 11/32, mostly at low σ. Spearman of n10 − n5 vs σ = −0.50 (p 0.004).

**Eval** (51 crops, input 0): C8 21.02 (= §77o-b O0); RL 21.36; GDN 24.74 (seen).
- **Primary:** RL − C8 = +0.35 dB [−0.007, +0.75], 28/51. **No difference shown.**
- **Ghosting:** echo medians C8 6.9e-4, RL 6.8e-4 (GDN 2.3e-4). RL does not reduce ghosting.
- **Sensitivity, unseen 34 crops (descriptive):** +0.74 [+0.33, +1.06], 21/34. The 17 shown crops were the first in processing order, not selected by outcome. The primary rules.
- **Clip split:** low +0.21 (14/32), high +0.57 (14/19). No Poisson-likelihood credit.
- **σ split (auditor, post-hoc, descriptive):** above-median σ +0.01 (13/25), below +0.67 (15/26). Spearman of RL − C8 vs σ = −0.26 (p 0.06). The gain does not track the noise level.
- **Uncovered score share:** median 0, max 0.25 (one crop).
- **Cross-run context:** §77p P0 = 23.65 on the same crops and input (its own claims.json). P0 − RL = +2.29, P0 − C8 = +2.63, GDN − P0 = +1.09 (seen).

**Visual** (5 crops inspected, labelled, anecdotal): RL avoided C8's colour-speckle explosions on dark crops but was softer, and showed echo bands on high-contrast edges.

**Next step:** the rule is not met by the CI. The VM step (an RL-unrolled fine-tune) needs the user's visual preference, and a blind pairwise RL* vs C8 check is offered first (X1).

**Process note:** a first readout reached the user before the auditor's wording check. It said "removes the noise explosions" and "more iterations are worse" without the qualifications above, and was corrected the same turn.
