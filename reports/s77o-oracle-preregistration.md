# §77o pre-registration: oracle bounds on repairing the measurement (14 Nov 2026)

Committed before any output on the 51 crops. The auditor proposed this in its 14 Nov plan review ("a cheaper decisive test … inference only"). The user's go is from 14 Nov: "and if there're additional experiments, towards our goal - go ahead!". This file goes into docs/019 as §77o, beside §77m.

**Question.** Codex's correction-head line (S82–S90) repairs the measurement y and keeps the exact H. If such a repair were perfect, would the exact-H chain beat GyroDeblurNet on the dataset's own kind of y? If not, no correction head can win, and the next step is a learned prior (an unrolled network with the exact H), or a negative conclusion for that line.

**Data.**
- The 51 held-out §72 B1b TRAIN crops: `reports/s72-b1b-crops.json` minus the 9 `B1B_SEEN`; 11 scene groups. They were fixed on 8 Nov.
- GyroDeblurNet was trained on these frames, so every comparison with it is biased in its favour.
- §73 G1 already restored these crops with two other arms, so the set is development data, not held-out evidence.
- Nothing sealed is touched.

**Rendering.** The RSBlur formula (`rsblur.synthesize`), recomputed in float64 with numpy's RNG as in `s77_sweep.pg_observe` (platform-stable), with the per-crop draw `rsblur.sample(rng(case))`:
- Y = render(avg_blur, sat_mask, noise; seed case+1): dataset-like y, with objects (in avg_blur), saturation, the colour round trip and PG noise.
- Yc = render(H·x, 0, no noise): the consistent version.
- bad = §72 `fg_mask(avg_blur, H·x)` ∪ dilate3(sat_mask > 0 ∪ render(avg_blur, sat_mask) ≥ 0.98).

**Arms.** All use current8 (the paper's restorer) with the exact-gyro H, blind σ floored at 0.005, and the light_y mask.

| arm | observation | what it bounds |
|---|---|---|
| O0 | Y | the baseline gap |
| O1 | Y, with bad pixels dropped from the data term | perfect "detect and down-weight" |
| O2 | render(H·x, 0, noise; same seed) | perfect "repair": the best any measurement-correction head could hand the solver |
| O3 | O2 + oracle per-pixel data weights (σ_ref/σ_i)², capped at 1 | perfect repair + perfect noise model |
| Oc | Yc, noise-free | descriptive: what the noise costs |
| gdn | GyroDeblurNet on Y, exact-gyro field | the reference |
| gdn_O2 | GyroDeblurNet on O2's y | descriptive |

In O3, σ_i is the exact PG std through the gains and CCM, and σ_ref is O2's blind σ, so the schedule is unchanged. The first draft used σ_ref = the 5th percentile of the map; the smoke showed it collapses to the 1e-3 clamp, so it was fixed before any run.

**Scoring.** The §68 central-192 scope, display PSNR primary, linear descriptive. Δ = arm − gdn and arm − O0: mean, median, wins/51, group wins/11, and a cluster bootstrap over the 11 groups (10k, rng 0). Also unconverged counts, the number of crops with saturation and with bad > 1% of the scope.

**Decision rule (auditor's, fixed now).**
- **Correction-head line closed:** O3 − gdn has mean ≤ −1 dB. No measurement-correction head can win, even a perfect one. Next comes the learned-prior arm (an unrolled network with the exact H, under its own pre-registration and L4 quote), or a negative conclusion for the correction-head line.
- **Correction-head line worth scaling:** O2 or O3 beats gdn with CI low > 0 while O0 loses. The target is the O3 − O0 headroom.
- **In between:** reported as inconclusive. The head line may be pursued, but only within the measured O3 − O0 headroom.
- O1 vs O2 separates "down-weight" from "repair".

**Prediction (written before the run, from E1 as motivation only; the S-test is spent).** On the test set, ours on camera-noise y was 1.39 dB below GDN on the dataset y. The per-pixel noise map was worth +0.48 dB. I therefore predict:
- O2 − gdn ≈ −1.5 dB;
- O3 − gdn ≈ −1 dB;
- O0 − gdn ≈ −4 to −5 dB.

These are TRAIN crops GDN has seen, so I expect the gaps to be larger than on test. If O3 − gdn ≤ −1 dB, the measurement line is closed and the remaining gap is the prior's.

**Cost.** MPS, one job at a time; checked before launch that no other MPS job runs. The first smoke (case 4288, first O3 draft) took 499 s per crop. The second (case 2991, final O3; all arms converged) took 108 s. 51 crops are expected to take about 1.5 h, worst case 7 h. No GPU units are used.

**Outputs.** `rows.jsonl`, `claims.json` and their sha256 sidecars, in `/Volumes/PortableSSD/Zohar Research/benchmarks/s77o-oracle/`.
