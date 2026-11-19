# §77t pre-registration: GDN-capacity residual compensator on top of the physics chain (18 Nov 2026)

Committed before any training or eval output. The cache precompute (data generation) started before the commit, as the auditor allowed. The auditor reviewed the plan on 18 Nov; blocker fix (a) and the Q1–Q3 notes are applied.

**User (18 Nov):** "please return to this arm … try make this work … we have to learn how to use the residual y−Hx and compensate with it. we need capacity for this I think, and it's also important to find where is best to feed it's output back, so the overall restored image will be with none ghosting and ringings. Run! dont stop untill you have results."

**Design history:**
- §76 (user decision W, 9–10 Nov) allows a warm start from GDN's released weights: weight initialisation only, never GDN outputs as targets, so it is not distillation.
- §76 step 0b (FAIL) tested a hand-made gate; the auditor said any revived branch must take a denoised physics input. Here the gate is learned, the physics input is the trained §77p chain output, and the residual is an explicit input.

**Question.** With GDN-class capacity, does feeding the physics output x_phys and its residual y − H′x_phys into the restorer beat the same network without physics, and GDN, on real images? Which injection point works best?

## Components

- **Physics branch (frozen):** the §77p model (best-step=001400, sha 92ecf3d3…) on (y, H′, blind σ floored at 0.005, mask support ∧ ¬light_y) gives x_phys. Also r = M ⊙ (y − H′x_phys) and the mask M.
- **Compensator:** GyroDeblurNet's architecture (NAFNet, width 32, encoders [2, 2, 2], 16 middle blocks, decoders [1, 1, 1]) with its 16-channel gyro field built from H′ (`s71_phase0.gdn_field`). It starts from the released weights (sha 2583f206…), 16.3 M parameters. GDN's one BatchNorm (in the spatial attention) stays on its released running statistics during the fine-tune, so G and E equal GDN exactly at init (unit test `tests/test_hybrid.py`). In train mode with batch statistics they would not.
- **Arms, which differ only in where the physics enters and where the output is anchored:**
  - **G (control, capacity without physics):** input y; output y + net(y) (GDN as released). At init it is GDN.
  - **E (early fusion into the learned restorer):** input [y, x_phys, r, M] (10 channels). The extra intro weights are zero-initialised; output y + net(·). At init it is GDN.
  - **C (compensator on the physics output):** the same 10-channel input; output x_phys + net(·), with the last conv zero-initialised. At init it is the physics chain. The network learns to correct x_phys using the residual.
- **Descriptive add-on (eval only, no training):** C+DC, which feeds C's output back into one more data-consistency + DRUNet stage of the frozen chain (the stage-8 ρ, σ). It tests "feed back into the solver" vs "stop after the compensator".

## Data (synthetic only; no real data and no GDN outputs used in training)

- **Pool:** the §77p pool: 400 train ids (scene-leak guards as §77p), 256² crops. Precomputed draws: 4 per id, i.e. 1600 train samples, from `ExactHCrops(seed 0, perturbed_share 0.75)`.
  - Observations: 75% GDN recipe, 25% consistent.
  - Operator: 75% perturbed gyro H′ (§26/§31 ranges), 25% exact.
- **Val:** the 8 val ids × 4 fixed draws (seed 1), 32 samples.
- **Cache:** per sample, y, x, x_phys, H′x_phys, M, support and field are cached to SSD `benchmarks/s77t-hybrid/cache` (fp16 images/field; sha256 manifest). The same cache serves all three arms.

## Training (Lightning; `training/configs/s77t/hybrid.py`, arm ∈ {G, E, C})

- **Loss:** L1 to x on the exact support. AdamW, lr 2e-5 (§76 A′), 200 warmup steps, cosine to 1e-7; batch 8; gradient clip 0.5.
- **Length:** at most 6000 steps, val every 250. Early stopping on val L1 with patience 6 val checks, min_delta 1e-5 (user, 17 Nov). Timer cap 4 h per arm.
- **Checkpoint:** the best by val L1.
- **Hardware:** MPS under caffeinate, one arm at a time, in the order G, E, C. Identical seeds and samples across arms.

## Evaluation

**Synthetic (descriptive plus arm choice):** the 51 §77o-b crops at 384², group bootstrap over 11 groups.
- **Inputs:**
  - Y (GDN dataset render) with the exact H (0);
  - Y with the §77r eval perturbation H′ (p);
  - H x filled, consistent (c).
- **Arms:** released GDN (gdn), G, E, C, C+DC and x_phys (§77p).
- **Contrasts:** E − G and C − G (does physics add on top of capacity), best − gdn, and C − x_phys.
- **No arm selection (auditor blocker, fix (a)).** G, E and C all start from GDN's weights, which have seen every S-train crop (eval, pool and val), while C's output is anchored on the unseen chain. A synthetic pick would be biased by the seen-content advantage, so both E and C go to the real gallery.
- **C+DC:** descriptive only; never a gallery candidate.
- **Also reported:** G − gdn (what fine-tuning on our renderer does to GDN by itself), and the §76 gyro-echo covariance as a descriptive ghost metric for every arm.
- **Caveat:** GDN has seen these frames (S-train), which inflates gdn and every GDN-initialised arm (G, E, and C's network). G, E and C are fine-tuned on other S-train ids. Every synthetic number for these arms carries this caveat.

**Real (primary):** R20, 20 scenes (§70 inputs; field = gdn_field of our H; x_phys = §77p at blind σ floored at 0.005, i.e. P0b).
- **Gallery:** a four-way blind gallery: E vs C vs G vs GDN cached. Same layout, catch items (4), sealed key (sealed before showing) and best/ghost answers as §77p R20. Seeds "s77t-r20-items" and f"s77t-r20-key-{item}"; letters A–D.
- **Reading, per hybrid arm H ∈ {E, C}:**
  - **Works on real:** H best, or "-" with H among the panels, on ≥ 8/20, AND H best more often than G. Holm across the two arms, applied to the sign test of H best vs G best on decisive items.
  - **Physics adds nothing on real:** G best ≥ H best (capacity alone explains any gain). A G below GDN would mean the fine-tune hurt real generalisation, which is reported as context.
  - **GDN dominates:** GDN best on ≥ 15/20.
  - Ghost wins are reported next to best.
- **Training-data note:** G/E/C train on S-train ids GDN also trained on. No R20 data in training.

## Predictions

- **Synthetic:** G − gdn ≈ −0.3 dB (seen advantage lost to the fine-tune); E − G ≈ +0.3 dB; C − G ≈ +0.5 dB at 0 and c, and ≈ 0 at p. C beats x_phys by ≥ 1 dB at p.
- **R20:** GDN still best on ≥ 15/20 (probability ~55%). H ≥ 8/20 (~25%).

## Cost

- **Cache:** ~5.2 s per sample × 1632, about 2.4 h.
- **Training:** ≤ 4 h per arm × 3, so ≤ 12 h.
- **Eval:** ~1.5 h synthetic, 20 min R20.
- **Total:** MPS only, no GPU units. Expected about 10 h, worst case about 16 h.

## Outputs

- **SSD** `benchmarks/s77t-hybrid/{cache, train-G, train-E, train-C, eval, r20}` with sha256 sidecars in shasum -c format, written by the scripts.
- **Weights:** `~/thesis/weights/s77t-hybrid/`.

## Deviations

- **T-D1 (19 Nov, before any cited output): MPS fallback for the deformable conv.** The first launch failed on all three arms at the first backward: `torchvision::_deform_conv2d_backward` has no MPS kernel. Training now runs with `PYTORCH_ENABLE_MPS_FALLBACK=1`, so that one op's backward runs on CPU and everything else stays on MPS. The crash logs are archived in SSD `benchmarks/s77t-hybrid/attempt1-mps-deform-crash/`. No other change: same config, cache and seeds.
- **Observation, no change (smoke, not cited):** on about 5% of the train samples, GyroDeblurNet's own output at init blows up (L1 to x up to 11.9, against ~0.1 for y). These are the samples whose field exceeds about 18 px per segment. For comparison, the exact field on the 51 eval crops stays ≤ 10.1 px, and the §77r eval perturbation reaches 23.7 px. The data is kept as preregistered: not exploding on large or wrong fields is part of the task, gradient clipping (0.5) bounds those steps, and val, the early-stopping monitor, has no such samples. Train L1 is therefore dominated by these samples and is not comparable to val L1.
- **T-D2 (19 Nov, 10:03): terminated by the user; no evaluation.**
  - User: "stop any local training now, and move them to VM"; then: "C arm isnt relevant because we use GDN as our refiner, which we dont want." Earlier the same day: "taking GDN as refiner is rediculous... I'd rather have distilation or taking a few blocks from it."
  - **State at the stop:** G stopped by early stopping at step 3499 (best step 2000, val L1 0.01123). E stopped by early stopping at 3249 (best 2750, 0.01130). C was stopped by the user at ~3889 (best 2750, val L1 ≈ 0.0155, 4 of 6 patience checks used). The C metrics log is in `~/thesis/weights/s77t-hybrid/C/logs/`.
  - **What it means:** none of the synthetic, R20 or gallery evaluations ran, so §77t gives no reading of any kind. The val numbers above come from GDN-seen S-train crops and are not citable as results.
  - The checkpoints are kept in `~/thesis/weights/s77t-hybrid/`.
