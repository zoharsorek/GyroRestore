# §77o-b pre-registration: the oracle bounds without the zero frame, and the frame's cost (15 Nov 2026)

This is committed before any output on the 51 crops. It goes into docs/019 as §77o-b. The user's go is from 14 Nov: "and if there're additional experiments, towards our goal - go ahead!". The design was approved by the auditor on 15 Nov (B1–B4, plus 3 items).

**Why.** In §77o, C3 found that MotionBlur.forward is zero outside H's support. Every hx-based observation therefore had a black frame over about 20% of the 384² crop: O2, O3, O3u, Oc and gdn_O2. Y does not have that frame. The §77o readings are retracted (0d299c3); only its verdict, "inconclusive", stood, and that is now pending this run.

§77 E1 built its y the same way (s77_e1.py:179). Its ours − GDN comparisons on y = Hx may therefore include a frame effect that nobody measured inside central-192. The S-test is spent and is NOT re-run. Instead, this run sizes the effect on these development crops.

**Data.** §77o's 51 held-out §72 B1b TRAIN crops in 11 groups. They are §73 G1 development data that GyroDeblurNet has seen. Nothing sealed is touched. The smoke used crop 2991 (a B1B_SEEN crop, not in the set).

**Observations.**
- hx_framed = H·x, as in E1 and §77o.
- hx_filled = H·x inside the support and avg_blur outside. Inside the support the two agree to about 52 dB in scope.
- Seam guard: the PSNR of H·x against avg_blur in a 3 px band just inside the support. The smoke gave 34.7 dB (mean |Δ| 0.006).

**Arms.** "ours" is current8 with the exact H; GDN uses its exact field.

| arm | y | ours | GDN |
|---|---|---|---|
| none framed / filled | hx_framed / hx_filled (E1 rung i) | ✓ | ✓ |
| g005 framed / filled | the same + 0.005·n, torch seed = case (E1 rung ii) | ✓ | ✓ |
| O0 / O0z | Y / Y with the frame zeroed (same noise realisation) | ✓ | ✓ |
| O2f | render(hx_filled, sat 0, PG noise, seed case+1) | ✓ | ✓ |
| O3f / O3uf | O2f + oracle diagonal weights, capped at 1 / at 25 (as §77o) | ✓ | |
| O4f | O2f + full 3×3 per-pixel covariance oracle (see below) | ✓ | |
| Ocf | render(hx_filled, no noise) | ✓ | |
| Oaf | O2f restored by E1's blind noise-map mode "a" (s73_b2.restore), descriptive | ✓ | |

O4f uses render's exact output noise covariance per pixel, Σ = Bᵀ diag(shot·raw + read) B with B = diag(gains)·(ccm @ xyz2lin).
- The whitening is W = σ_ref·Σ^{-1/2}, with σ_ref = O2f's blind σ, so the schedule is unchanged.
- It is applied as W·H and W·y, with initial = y, as O3u is.
- The weights W² have their eigenvalues capped at 25 (W's at 5), which is O3u's cap acting on a matrix.
- Unit check: uncapped, W Σ W = σ²I to 1.5e-11, and diag Σ matches render's std² to 5e-8.
- Clipping is not modelled.

**Readings.**
1. **Frame cost** = filled − framed, for each method (ours, GDN) at three noise levels: none, g005, and the dataset's PG (O0 − O0z).
   - **Net effect** on ours − GDN = (ours − GDN)_framed − (ours − GDN)_filled. This is how much the frame shifted E1-style comparisons. A positive value means the frame flattered ours.
   - **Rule (auditor):** E1 is unaffected at a noise level if the net's 95% group CI lies within ±0.3 dB. Otherwise the paper adds a caveat to E1 at that level, stating the dev-measured net and its CI. The match is: E1 rungs (i) and (ii) to none and g005; E1 pg to pg_dataset, with O0z as the framed proxy.
2. **Oracle bounds (A2 with the C1 joint anchor).**
   - The bias stays framed against E1's framed pg anchor (B1): b_i = (O2 − gdn_O2)_i from §77o's rows (same crops and seeds) − E1 pg.
   - arm_corr = mean[(arm − gdn) − (O2 − gdn_O2)_framed] + E1 pg. The CI comes from a joint bootstrap of §77o groups and E1 blocks (10k, rng 0).
   - b̂_filled − b̂_framed is reported descriptively.
   - The best noise oracle is the one with the highest corrected mean among O3f, O3uf and O4f.
   - **Scale:** O2f or the best oracle has a corrected CI low > 0, while O0 − gdn has CI high < 0.
   - **Closed:** the best oracle's corrected mean is ≤ −1 with CI high < 0.
   - **Otherwise:** inconclusive.
3. **Within ours (raw, paired):** O3f − O2f, O4f − O2f, O4f − O3uf, Oaf − O2f, and Ocf − O3f, the residual PG cost. O2f − O0 is not noise-paired (B3: the variance is accepted).
4. **Reproducibility:** O0 and gdn against §77o's rows (max |Δ|).
5. Unconverged solves, counted per arm and kept.

**Prediction.** It was written after the one-crop smoke on crop 2991 (outside the set), which is disclosed. On that crop:
- frame cost, none: ours +3.3 and GDN +0.6;
- O3f 24.3, O4f 24.4, Oaf 24.3, O2f 21.3, Ocf 25.7, gdn 27.1.

On the 51 crops I predict these means:
- frame cost, none: ours +1 to +3, GDN +0.2 to +1. Net (ours − GDN shift) −0.5 to −2.5, i.e. the frame hurt ours more, so E1 understated ours.
- g005: the same sign, with a net of −0.3 to −2.
- pg_dataset: a net of −1 to +0.5.
- O3f_corr between −0.5 and +1.
- O4f − O3uf between 0 and +0.5.
- Oaf − O2f between +1 and +3.
- Ocf − O3f between +1 and +2.5.

**Cost.** MPS, one job; no other MPS job will run (ps evidence recorded at launch). §77m-b runs on CPU concurrently. The smoke took 485 s per crop, so 51 crops are expected to take about 7 h, worst case 12 h. No GPU units are used.

**Outputs.** rows.jsonl, claims.json and their sha256 sidecars in `/Volumes/PortableSSD/Zohar Research/benchmarks/s77ob-oracle/`. The smoke row is in s77ob-oracle-smoke/.
