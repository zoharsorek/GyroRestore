# §77r pre-registration: per-image robust head + perturbed-gyro training (17 Nov 2026)

Committed before any training output. The user said "go ahead, run it on MPS" (17 Nov). The auditor approved the outline (17 Nov) with conditions Q1–Q3; all are applied below.

**Why.**
- §77p's learned prior closed the synthetic gap to GDN, but on real R20 the user preferred GDN 19/20 (P0 0/20).
- §77p-D: GDN's output re-blurred by our H leaves an edge-structured residual on real frames. That is consistent with H error, though not established.
- GDN's recipe trains with inaccurate gyro; §77p trained on the exact H only.
- The decision-log trace (17 Nov): a per-image (σ, c) predictor was never trained to completion and never run on R20. §32's predictor collapsed to a constant (σ ≈ 25/255, c at its cap) along the c·σ² valley. Per-image σ/c headroom was ~0.1 dB with H right and ~0.6 dB with H wrong (§30).

**Question.** Does a learned prior that is trained to tolerate gyro-H error, with a per-image robust data term, move real-image preference toward GDN? This is the user's stopping question, now tested against H error.

## Model (`gyrorestore.unrolled.Unrolled` + `RobustHead`, commit below)

The §77p model plus a per-image head. A small CNN (3 stride-2 convolutions, width 16, then a masked mean pool and a linear layer initialised to zero) reads y in display gamma and the data mask. It outputs:
- **a** (|a| ≤ log 4): σ_img = σ_y · e^a, with σ_y = blind σ floored at 0.005, as trained. The DPIR schedule runs on base σ_img: σ_k ∝ e^{a t}, ρ_k ∝ e^{2a(1−t)}.
- **k** ∈ [1, 100], initially 30: the robust scale c = k · σ_img.
- **Per-pixel data weight**, from the second stage on: w = max(1/(1 + r²/c²), 0.05), where r² is the channel-mean squared residual (y − H z) of the current iterate (detached).
  - It has one degree of freedom per image. No network emits a per-pixel w (auditor Q2).
  - light_y stays a hard mask.
  - c = k σ, not a free c, so §32's c·σ² valley cannot be reached.

**Init:** warm start from the §77p checkpoint best-step=001400 (sha256 92ecf3d3…). The head is fresh at a = 0, k = 30. Smoke on real pool crops: w_mean 0.996 (val), none below 0.2, i.e. ≈ neutral.

## Training (config `training/configs/s77r/robust.py`)

- **Pool, loss, schedule:** the §77p pool, single image_l1 loss, optimiser and schedule (prior lr 1e-5, MLP lr 1e-3, head lr 1e-3, 2000 steps, batch 1, gradient clip 0.5).
- **Timer cap:** 10 h.
- **Model operator H′:** a perturbed gyro on 75% of samples, the exact H on 25%.
  - The perturbation is `perturb.sample(..., dr=True)`, the auditor-frozen §26/§31 ranges: t_d sync (N(0, 6 ms), clipped at 20), bias, GDN white noise, pivot, focal, OIS gain, gyro→camera alignment.
  - Its 20% "clean" draws carry only the B6-fair supplement noise.
  - Objects are dropped (world-side; the stored observation is the world).
  - Seeded per (seed, case, draw). Magnitudes come from the literature and sensor specs, never from R20.
- **Observations:** as §77p (75% GDN recipe, 25% consistent). The data mask is support ∧ support(H′) ∧ ¬light_y. The loss region is the exact support ∧ the central 192².
- **Val:** the 8 §77p val crops, with fixed draws (seed 1) from the same mixture.
- **Checkpoint:** the best by val/loss/image_l1.
- **Logged per step:** σ factor e^a, k, mean w, and the share of w < 0.2.
- **MPS only:** the only MPS job running.

## Evaluation

**Synthetic, descriptive:** the 51 §77o-b crops at 384², with the §77p eval inputs.
- **Exact H:** R0 (Y), R2 (y2f), Rc (H x filled), against §77p's P0, P2 and Pc rows (same inputs).
- **Perturbed H:** one fixed draw per crop, `perturb.sample(random.Random(f"s77r-eval-{case}"), 1280, 720, clean=False, dr=True)` with objects dropped. Arms on Y:
  - Rp (new model);
  - Pp (§77p model);
  - gdn_p (GDN with its field from the perturbed H′).
- **Reported:**
  - Rp − Pp and Rp − gdn_p, raw, with a group bootstrap (the seen-crop anchor is defined for exact H only);
  - R0_corr, R2_corr (§77p's joint anchor);
  - per-crop σ factor, k, mean w and w < 0.2.

**Guard:** Rc − Pc ≥ −0.5 dB (robustness must not cost the consistent-model result).

**Collapse check:** across the 51 crops at exact H, std(log k) < 0.05 and std(a) < 0.02 means "the per-image head collapsed to a constant", reported as such.

**Real, primary: one rating session with the user** (auditor Q3):
1. **Three-way blind:** R (own σ: blind floored at 0.005, times its learned factor), P0b (§77p at blind σ floored at 0.005, as trained, which fixes the R20 deviation) and GDN (§70 cached). Same layout, catch items, sealed key and answer format as §77p R20, with new seeds ("s77r-r20-items", f"s77r-r20-key-{item}").
2. **Two-way blind:** P0b vs current8 (§74a design: 20 scenes plus 6 catch pairs, randomised sides, sealed key, best and ghost), in the same sitting, with its own key.

**Reading** (three-way, 20 real items):
- **Stopping evidence:** GDN best on ≥ 15/20. The learned-modules line has then been tested against H error as well (pilot scale, the §26 proxy for real gyro error).
- **Progress:** R best, or "-" with R among the panels, on ≥ 8/20. Then GPU scale-up, with a quote to the user.
- **Otherwise:** inconclusive.

Ghosting is reported next to "best". The two-way is descriptive: P0b vs current8 with a two-sided sign test on decisive pairs.

## Predictions (written before any output)

- Rc − Pc ≈ −0.2 dB (guard passes).
- Rp − Pp ≈ +1.0 dB.
- R0_corr ≈ +0.3.
- The head varies per image (no collapse), with k falling on perturbed draws.
- R20: GDN still best on ≥ 15/20 (my probability ~70%).
- P0b vs current8: P0b preferred on most decisive pairs.

## Cost

- Training: ~11–12 s per step on MPS (smoke), so ~7.5 h for 2000 steps plus val; cap 10 h.
- Synthetic eval: ~2 h. R20 restores: ~30 min.
- User rating: ~35 min for both galleries.
- No GPU units.

## Outputs

- `benchmarks/s77r-robust/` on the SSD: train/, eval/, r20/, with sha256 sidecars.
- Weights: `~/thesis/weights/s77r-robust/`.

## Amendment R1 (auditor, 17 Nov; before any val/eval output)

1. **Bound pinning:** report the fraction of crops with k at either bound (1 or 100) and with a at ±log 4. If more than 50% sit at k = 100, the robust term is effectively off. That is read as "head inactive", not as a robustness result.
2. **Perturbation exposure:** report the train and val draws: the share of exact-H, clean (B6-fair-only) and perturbed draws, and the distributions of per-draw t_d and OIS gain. These are recomputed from the seeds, since the draws are deterministic per (seed, case, draw).
3. **Sleep:** training runs under `caffeinate -i -w <pid>` (started 17 Nov, pid 24612), which prevents idle sleep. Any pause, e.g. a closed lid, is recorded, as in §77p.

## Deviation R-D1 (17 Nov, before the pre-registered eval)

Interim look, no decision taken from it (auditor wording).
- **What ran:** the step-1300 best checkpoint, while training was running, on CPU, into scratch space (not cited).
  - 4 of the 51 eval crops (synth --limit 4: 4923, 1471, 2698, 2763);
  - 3 R20 scenes (002, 005, 014; arms r and p0b), which I inspected visually; the user did not see them.
- **What it was:** a user-requested preview. It was not in the plan.
- **Rules from here:** it must not shape the §77r wording. No further interim looks at eval crops or R20. The checkpoint is still selected by val, and the user remains the blind rater.

## Deviation R-D2 (17 Nov 22:23, before any pre-registered eval output)

Training was stopped at step ~1850 of 2000 on the user's instruction ("stop training and move on").
- Val had plateaued since step 800: val PSNR 33.4–33.6, best checkpoint best-step=001300 (val L1 0.0222), with no later improvement across 5 val checks.
- The checkpoint used is unchanged: the best by val L1, as pre-registered.
- **For future runs (user):** define early stopping with patience in the config.

## Sealed gallery keys (17 Nov, committed before the user sees either gallery)

- **Three-way T** (R / P0b / GDN, 20 scenes + 4 catch items, letters ABC): `blind_key_T.json` sha256 be5b4a3913c1fd5d7f8b08e5c773cc5303c9216305946d1c520c196f2a096a5d
- **Two-way W** (P0b / current8, 20 scenes + 6 catch pairs, letters XY): `blind_key_W.json` sha256 92070d4d8bebf164e60a5656fc4c957d537b1e9683b0c7b5aec85e7a9373a41c
- **Pages:** SSD `benchmarks/s77r-robust/r20/page/index_T.html`, `index_W.html` (page.sha256). The keys stay unopened until the user's answers are committed verbatim.
