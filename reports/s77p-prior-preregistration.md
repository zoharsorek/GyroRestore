# §77p pre-registration: a learned prior inside the exact-H chain (15 Nov 2026)

Committed before any training output. The training pool's ids, bands and crops (`pool/manifest.json` on the SSD) are fixed from gyro, index, dHash and sharp/blur files only, before training. This file goes into docs/019 as §77p.

**User, 15 Nov:** "go ahead. and continue experimenting -> analyzing results -> concluding -> so on.. We want to stop trying when we truly get the impression that our pipeline, even with enhancements or learned modules and parameters, cant overcome the real image distortion that isnt measured in gyro". The auditor approved the plan on 15 Nov with changes 1–6, all applied below.

**Why.** On §77o-b's 51 GDN-seen TRAIN crops (descriptive, no new run):
- Camera noise costs ours +4.86 dB (51/51) with a perfect repair; it costs GDN +0.40.
- σ 0.005 Gaussian noise costs ours +2.18 and GDN +0.12.
- Saturation and objects cost ours +1.77 and GDN +0.16.

So most of our noise cost is not irreducible, and the classical prior and schedule are the lever. GDN's invariance on seen crops may be partly memorisation.

**Question.** Can current8, made trainable on the same exact-gyro H and trained on GyroDeblurNet's own synthesis recipe, beat GDN on that recipe's y? Can it at least do so given a perfect measurement repair?

## Model and training

The model is `gyrorestore.unrolled.Unrolled`:
- 8 HQS iterations with warm-started truncated CG, 20 steps per iteration;
- one shared colour DRUNet, initialised from the KAIR checkpoint and denoising in display gamma (`gamma_prior` = current8's `gamma_denoise`, with σ kept differentiable);
- per-iteration (ρ, σ) corrections from an MLP of log σ_y, which are 1 at init, bounded ×/÷4;
- blind σ floored at 0.005 and the data mask support ∧ ¬light_y, both as in current8.

Training uses the Lightning module `training/lightning_modules/unrolled_module.py` with config `training/configs/s77p/prior.py`:
- **Loss:** a single image_l1 to sharp on support ∧ the central 192².
- **Optimiser:** AdamW, with lr 1e-5 for the prior and 1e-3 for the schedule MLP. Warm-up is 50 steps, then cosine. Gradient clip 0.5.
- **Steps:** 2000 at batch 1, validating every 100.
- **Wall-clock cap:** a Lightning Timer stops the fit at 8 h.
- **Device:** MPS, the only MPS job.
- **Checkpoint:** the best by val/loss/image_l1.
- **Weights:** `~/thesis/weights/s77p-prior/pilot`. Logs and outputs are copied to the SSD with sidecars.

## Data

The pool comes from `examples/s77p_prior.py pool`, using GyroBlur-Synth TRAIN ids 1–5500 from repo-data.

**Held out:**
- All 60 §72 B1b crops: the 51 eval crops plus the 9 B1B_SEEN.
- For each of their 11 scene groups, the id span ± 384 (§33's same-scene gap of 184 plus the 200 scene-leak guard), and every id within 10 dHash bits of any B1b frame.
- The bands are logged in `manifest.json` (`held_bands`).

**Val:** 8 ids, seeded (rng 7700), pairwise > 768 apart. Training ids are then kept ± 384 and > 10 dHash bits away from them too (`val_bands`). Val is therefore disjoint from both training and the 51 crops.

**Train:** 400 ids from the same seeded order.

**Crops:** one 256² crop per id, the centre of E1's `crop_box`, with H at 256² from the exact gyro.

**Observations, drawn at load time:**
- 75% "dataset" draws: `rsblur.synthesize(avg_blur, sat_mask, a fresh rsblur.sample draw)`, i.e. saturation, the colour round trip and PG noise. This is GDN's training recipe.
- 25% "consistent" draws: H x inside the support, avg_blur outside, plus N(0, s²) with s ∈ {0, 0.005, 0.01}.
- Val uses one fixed dataset-type draw per crop.

## Evaluation

The 51 §77o-b crops at 384². §77o-b's inputs are re-derived with the same seeds: Y, y2f (perfect repair, PG), hx_filled (noise-free) and hx_filled + 0.005 noise.

**Arms:**
- **P0, P2, Pc, Pg:** the trained model on those four inputs, at the training CG budget (primary).
- **I0, I2:** the untrained init at the same budget.
- **I0x:** the init with converged CG (1500 steps, rtol 1e-6), a reproduction check against current8's O0 row (expected within ~0.1 dB).
- **GDN on Y** is re-run as an input-reproduction check against the §77o-b row; the maximum |Δ| is reported.

**Scoring:** the §68 central-192 scope, display PSNR, with §77o-b's rows for every classical and GDN arm. Corrected values use §77o-b's joint anchor:
- arm_corr = mean[(arm − gdn) − (O2 − gdn_O2)_§77o] + E1 pg;
- §77o groups and E1 blocks are resampled independently, 10k draws, rng 0.

**Reported (auditor change 4):**
- P0_corr, P2_corr;
- P0 − O0, P2 − O2f, P2 − O3f, P2 − Oaf (the learned prior must beat the oracle- and blind-weighted classical chain);
- Pc − Ocf (the clean guard), Pc − gdn_none_filled;
- Pg − gdn_g005_filled and Pg − g005_filled (the consistent-model claim's second rung);
- P − I at equal solver budget (the clean learned gain), and I0 − I0x (the truncation cost of the classical init), so P − O deltas read as prior plus solver budget;
- unconverged counts;
- the val curve.

## Decision (fixed now)

- **GO:** P0_corr CI low > 0. The next step is a GPU scale-up, with an L4 smoke quote of expected AND worst case for the user's go, then a blind visual R20 comparison vs GDN with no tuning on R20.
- **STOP-signal:** P2_corr CI high < 0, i.e. even with a perfect measurement repair this learned prior does not reach GDN.
  - It is "provisional" unless val has plateaued: in the last 25% of the run, val PSNR changes by < 0.1 dB.
  - Even a plateaued STOP concludes only "this unrolled DRUNet prior at pilot scale", not "the exact-H line cannot".
  - A real-image conclusion also needs R20 blind evidence.
- **Between:** P2_corr CI low > 0 but no GO. Repair (the correction head) becomes the target, bounded by P2 − P0.
- **Otherwise:** inconclusive.
- **Guard:** Pc − Ocf ≥ −0.5 dB, i.e. the learned prior must not destroy the clean advantage. It is reported with every verdict.

## Prediction

Written before any output:
- P2 − O2f ≈ +2 dB (half of the noise cost);
- P2_corr ≈ +0.8 [−0.2, +1.8];
- P0_corr ≈ −1 dB;
- Pc − Ocf ≈ −0.3.

## Cost

- **Smoke** (Lightning `smoke` config, 10 steps): reports s/step. The benchmark measured 9.3 s per training step at 256² on MPS.
- **Pilot:** about 5.2 h, capped at 8 h.
- **Eval:** about 2 min per crop, so about 1.7 h for 51 crops (worst case 4 h).
- Worst case: 8 h training cap + ~1.7 h eval ≈ 10 h, local, no GPU units.

## Outputs

- `/Volumes/PortableSSD/Zohar Research/benchmarks/s77p-prior/`: `pool/manifest.json`, the training logs and metrics, `eval/rows.jsonl` and `claims.json`, with sha256 sidecars.
- Weights go to `~/thesis/weights/s77p-prior/`.

## Amendment P1 (before any training; auditor-approved 15 Nov)

The approved split rule was infeasible. Transitive grouping by dHash ≤ 10 chains the B1b scene groups across the whole id range, and their span ± 384 bands cover ids 350–5543.

The first pool job stopped there: one val id (269), no training ids, no training or eval run. It is archived with its manifest as `benchmarks/s77p-prior/pool-v1-infeasible/`.

The 60 B1b cases lie in 734–5159, ~92 ids apart on average. Ids lying more than b from every case:

| b (ids) | 50 | 100 | 184 | 200 | 250 | 384 |
|---|---|---|---|---|---|---|
| ids left | 3581 | 2403 | 1428 | 1300 | 959 | 349 |

dHash is now a per-frame filter only, never transitive. A training id is kept iff all three hold:
- its `s_dev_split` gyro segment (the E1/§77m cluster labels) holds none of the 60 B1b cases and no val id;
- it is > 200 ids from all 60 cases and from every val id (the ≥ 200 scene-leak guard, above §33's same-scene gap of 184);
- it is > 10 dHash bits from all 60 frames and from every val frame.

Val follows the same rule against the 60, with ids pairwise > 400 apart and in distinct segments.

The manifest records the rejection count for each filter (`feasibility`). If fewer than 400 training ids remain, all of them are taken and N is stated; the guard is never relaxed.

**Readout caveat.** Our training frames are disjoint from the eval scenes only at the segment, 200-id and dHash level. TRAIN is video, so a distant reappearance of a scene that dHash misses is possible. Any residual scene overlap favours ours, so it works against the bias correction's assumption that ours is unseen. It is far smaller than GDN's advantage, since GDN trained on the eval frames themselves.

## Amendment P2 (before any training)

The P1 pool stopped on its assertion with 6 val and 108 train ids (`feasibility`: val rejected segment 1581, band 2984, dHash 1; train rejected segment 1749, band 3643, dHash 0). Only ~935 ids pass the held-segment and ±200 rules, in five stretches: 1–533, 951–1230, 1713–1752, 3283–3586 and 5360–5499. The val spacing I added (pairwise > 400 apart) spread the val bands over all of them.

The fix changes that spacing only; none of the auditor's guards change:
- Val is the 8 highest qualifying ids, in distinct segments.
- Their ±200 bands and segments then remove only the top stretch, so about 768 training ids remain (simulated before running, without dHash).

**Trade-off.** Val comes from one id stretch (8 distinct gyro segments). It serves only the plateau check.

## Amendment P3 (16 Nov; pilot invalid, rerun before any valid output)

**Fault.** The first eval crop (4923) failed the I0x reproduction check: I0x scored 11.05 dB vs current8's O0 21.63. Stage by stage on MPS, stage 1 matched current8 exactly. From stage 2 on, Unrolled's CG solve diverged (14.63 vs 16.28 dB). On CPU the same code equals current8 (21.573 vs 21.573 at CG 20).

**Cause.** On MPS at 384², with the cached MotionBlur, the 0-d view `rho[k]` inside the CG gave wrong solves. With a float or `rho[k].clone()` the solves are exact. A 16–256² shift-operator model does not reproduce it.

**Fix.** Commit affe276 clones the per-stage ρ and σ. After the fix:
- MPS gives 21.573 vs current8's 21.573.
- One training step's loss on three pool crops matches CPU exactly, and gradient norms match within 0.4% (float32).

**Pilot invalid.** It trained under the fault (all of training ran on MPS).
- Archived as `weights/s77p-prior/pilot-invalid-mps` and `benchmarks/s77p-prior/{train,eval}-invalid-mps`; the eval was stopped after 2 rows.
- No decision or claim is read from them.
- Seen before the fault was found: the val curve (33.5 → 34.0 dB, flat after step 1300) and one crop's P arms (P0 15.3, Pc 32.1 dB on 4923). Both come from the faulty solver.

**Rerun.** The config, pool, seeds and rule are unchanged; only the code is fixed. Training uses the same command into `weights/s77p-prior/pilot`.

**New gate before the full eval.** Run `eval --limit 1` first. Its I0x must be within 0.1 dB of §77o-b's O0 on that crop, or the eval stops. I0x − O0 is reported over all 51 crops, as already pre-registered.

**P3 audit additions (auditor, 16 Nov).**
- §77o and §77o-b are not affected. current8 (`pnp.restore_pnp`, which `s73_b2.restore` and `s77ob_oracle.current8` both call) passes `float(rho)` and `float(sigma)` to the CG and the denoiser, never a 0-d tensor view. No spot-check is needed.
- An MPS-only regression test (skipped without MPS or the SSD pool) compares Unrolled on CPU and MPS on a real pool H. It must fail on pre-affe276 code. It runs after training, since only one MPS job runs at a time.
- The invalid pilot's val curve does not inform the rerun's plateau judgement or the readout, beyond this disclosure.

## Result (16 Nov; auditor-verified)

**Verdict: BETWEEN** under the preregistered rule.

**Run.** Rerun with fixed code; checkpoint best-step=001400, sha256 92ecf3d3…. The Timer stopped training at step 1891 of 2000, because awake-but-paused time counted. Outputs are on the SSD in `s77p-prior/{train,eval}`, with sidecars.

**Reproduction checks.**
- I0x − O0 = −2e-6 dB over the 51 crops.
- GDN reproduction: maximum |Δ| = 0.0.
- I0 − I0x = +0.04 [−0.00, +0.10] (truncation cost of the init).

**Headline** (n = 51, 11 groups, joint seen-crop correction, E1_pg −0.936):

| Contrast | Raw vs GDN | Wins (groups) | Corrected | Wins (groups) |
|---|---|---|---|---|
| P0 | −1.09 [−1.59, −0.60] | 14 (2) | **+0.07 [−0.68, +0.87]** | 25 (4) |
| P2 | +0.48 [−0.15, +1.24] | 31 (7) | **+1.63 [+0.86, +2.46]** | 42 (11/11) |

The learned prior is indistinguishable from GDN on the dataset input after the seen-crop correction; this is not equality. With a perfect measurement repair it beats GDN in all 11 groups.

**Gap.** P2 − P0 = +1.57 [+1.15, +2.06] (38 wins, 11 groups). This is measurement inconsistency the gyro does not capture (synthetic): saturation, moving objects and the colour round trip on the support. It is not noise-paired. Real images add gyro error, OIS and real noise/ISP.

**Contrasts:**
- P0 − O0 +2.63 [2.20, 3.06] (49/51)
- P2 − O2f +2.43
- P2 − O3f +1.48
- P2 − Oaf +1.69
- P0 − I0 +2.59 (learned gain at equal budget)
- P2 − I2 +2.39

**Clean guard:** Pc − Ocf = +1.14 [0.80, 1.62] (41/51), passed.

**Consistent model:**
- Pc − gdn_none_filled +3.48
- Pg − gdn_g005_filled +3.17
- Pg − g005_filled +2.89

These are dev measurements on GDN-seen crops. The S-test is spent, so there is no new sealed claim.

**Plateau.** The rule failed (+0.20 dB over the tail, with an endpoint dip at step 1499). It qualifies only a STOP, so it does not bind here.

**Unconverged solves:** 345–357 of 408 for the P arms at CG 20 (truncated by design); 0 for I0x.

**Predictions vs actual:**

| | Predicted | Actual |
|---|---|---|
| P2 − O2f | +2 | +2.43 |
| P2_corr | +0.8 | +1.63 |
| P0_corr | −1 | +0.07 |
| Pc − Ocf | −0.3 | +1.14 |

**Caveats:**
- GDN has seen these crops (bias anchor from §77o-b).
- Narrow val (one id stretch).
- Possible residual scene overlap, which favours ours.
- Single seed, pilot scale, Timer truncation.
- The training renders use the eval's renderer (GDN's recipe), so P0's gain is in-distribution for the synthetic pipeline.
- Synthetic only: no real-image claim without blind R20.

**Next (auditor):**
1. A three-way blind R20 test (GDN, P0, current8), preregistered first.
2. Then §77q, a learned repair, bounded by P2.
3. No GPU scale-up yet.
