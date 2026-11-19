# §77u pre-registration: Richardson–Lucy post-processing of x_phys (descriptive control, 19 Nov 2026)

Committed before any cited output. A one-crop mechanics smoke ran first (CPU, scratchpad, never cited); its K = 0 reproduced the known §77p x_phys value on case 4923 (input p, 20.85 dB).

**User (19 Nov):** "did we try applying Lucy Richerdson algo as post-processing?" It was never run before; RL appears only as a citation in reports/s77_paper/related.tex.

**Auditor (19 Nov):**
- A descriptive control is OK.
- Fix K now and report K = 0 beside it.
- Not a gallery candidate.
- One MPS job at a time.

**Expectation:** RL inverts the same H′, so it should re-create the gyro echo and ring more as K grows. It never fills the null band (§71). It does add a Poisson likelihood and the saturation mask.

## Method

- **Crops:** the 51 §77o-b crops at 384², inputs 0 (Y, exact H) and p (Y, the §77r eval perturbation H′). The render, mask, blind σ and §77p model are exactly those of the §77t synth eval.
- **Iterations:** K = 10 masked RL iterations from x_phys under the same operator: x ← x · Hᵀ(M y / Hx) / Hᵀ M, clamped at 1e-6. Pixels H′ never reaches stay as x_phys.
- **Reported per input:**
  - mean display PSNR at K = 0 (= x_phys) and at K = 10;
  - the median gyro-echo covariance (§76 statistic, descriptive);
  - RL − x_phys with group-bootstrap CI and wins.
- **No reading rule and no follow-up method choice from this.** R20 is not run unless synthetic RL beats x_phys at p, in which case the auditor is asked first.
- **Clamp policy:** [0, 1] before display PSNR and echo, the same as §77t.

## Cost and outputs

- **Cost:** MPS, after the §77t eval chain, about 30–40 min.
- **Script:** `examples/s77u_rl.py`.
- **Outputs:** SSD `benchmarks/s77u-rl/` (rows.jsonl, claims.json, sha256 sidecars).

## Amendment A1 (19 Nov, before any cited output): PnP-RL arm

**User (19 Nov):** "maybe we should take lucy-richardson instead of our restorer, and add to it the denoiser?"

- **Added arm PNPRL:** RL replaces the CG data step of the §77p chain.
  - Per stage of the §77p σ schedule (8 stages, at the blind σ): 5 masked RL steps from the previous denoised image, then the frozen §77p DRUNet at that stage's σ.
  - Starts at y. Untrained: the denoiser and schedule are §77p's, and 5 inner steps are fixed now with no tuning.
- **Reported** like K = 10: mean display PSNR, median echo, and PNPRL − x_phys with CI and wins.
- **Descriptive.** If PNPRL beats x_phys at p or at 0, the next step (e.g. a trained PnP-RL) goes to the auditor first.
- **Why it could differ from the CG chain:** RL's Poisson likelihood should handle the GDN recipe's Poisson–Gaussian noise and saturation better (§77 E1 showed the CG chain fails under Poisson–Gaussian noise). Under a wrong H′ it still enforces y ≈ H′x, so the gyro echo is not expected to go away.

## Amendment A2 (19 Nov, before any cited output): off-the-shelf PnP-RL vs current8

**From the auditor,** after the user asked it directly: "should we try replacing our restorer with lucy-richardson with the pretrained denoiser?"

- **Arm C8 (current8):** CG + the off-the-shelf color DRUNet (sha-checked), DPIR schedule, 8 stages, CG 1500, rtol 1e-6, at the same blind σ and mask.
- **Arm PNPRL_ots:** the same off-the-shelf DRUNet and DPIR levels, with 5 masked RL steps per stage in place of CG. Starts at y.
- **Contrast PNPRL_ots − C8:** isolates the data step (RL vs CG) without A1's bias, where §77p's DRUNet was co-trained on CG iterates.
- **Reported** like A1. Descriptive, with the same reading rules.
- **Smokes (never cited):** one crop on MPS, 67 s per crop for all five arms. Full run ≈ 1 h on MPS.
- **Location:** not launched until the user says where to run it.

## Deviation U-D1 (19 Nov, 12:23): stopped by the user, relaunched with images

- **User:** "stop the run then, I want to visualy compare the ringings and ghosting, comparing with our pipeline when y is produced with GDN full distortion recipe."
- **First launch** (12:10, HEAD 1bcde5a): stopped after 8 crops, archived as `benchmarks/s77u-rl-attempt1-stopped/`. The only numbers looked at were a reproduction check on 6 of its crops:
  - C8 = §77o-b O0 within 1e-4 dB;
  - K0 = §77p P0 within 7e-5 dB.
  - No RL arm's numbers were looked at.
- **Change:** the script now also saves display-encoded PNGs (r_gyroblur_real.encode, the R20 convention) for input 0 (the GDN render, exact H): sharp, y, K0, K10, PNPRL, C8, PNPRL_ots, with a shasum -c sidecar per crop.
- Nothing else changed. The relaunch writes a fresh `benchmarks/s77u-rl/`.
- **Visual review:** descriptive, labelled (not blind), for the user's ringing and ghosting judgement. It changes no rule.

## Deviation U-D2 (19 Nov, ~12:50): stopped by the user after 16 crops, no stats

- **User:** "you can stop you current run", after the interim visual review of the first 12 crops (labelled page, user-requested).
- **Interim visual reading, descriptive** (12 crops, the user and Claude; not a preregistered reading):
  - C8 (CG + pretrained DRUNet) shows coloured noise "confetti" and streak ghosts on most crops;
  - PNPRL_ots (5 RL steps per stage + the same DRUNet) shows almost no noise explosion but is under-deblurred, with rainbow fringes at the coverage border;
  - K0 (§77p) is best on 11 of 12.
- **Status:** §77u is closed, with no statistics computed. Rows and images for 16 crops are kept in `benchmarks/s77u-rl/`.
- **Follow-up:** §77x, an RL iteration sweep with the pretrained DRUNet. User: "RL+pretrained DRUNet with more than 5 iterations is worth trying, as it almost doest exhibit explosions".
