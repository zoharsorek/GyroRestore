# §77w pre-registration: observation cleaner y → H x in front of the physics chain (19 Nov 2026)

Committed before any training or cited output. Mechanics smokes (MPS, scratchpad, never cited) checked only that the code runs and its speed.

**User (19 Nov):** "we should produce two Ys: 1. with exact gyro blur (where other distortions are degenerated e.g., saturation, camera noise) 2. with GDN distoration recipe - including all of them. then, the the residual target is the diff of those." And, on the plan: "sounds good".

**Why.** §77o-b (current8, 51 GDN-seen crops, display PSNR) measured our chain against GDN on each input:

| Input | Ours (dB) | GDN (dB) |
|---|---|---|
| consistent y = H x | 27.65 | 25.31 |
| H x + PG noise only | 22.79 | 24.90 |
| GDN recipe | 21.02 | 24.74 |

- **PG noise** costs the chain about 4.9 dB and GDN 0.4.
- **Saturation and the colour round trip** cost the chain about another 1.8 dB.
- **§77p's learned prior** recovered +2.43 on the PG-only input (P2 − O2f).

A cleaner that predicts δ = y − H x hands the chain the input it is good at. §77t, GDN as a refiner, was dropped by the user: "taking GDN as refiner is rediculous". §77v, the residual-ghost gate, is parked in favour of this.

**Not distillation and no real data:** the target H x is synthetic ground truth. No GDN weights or outputs are used.

## Cleaner

- **Architecture:** `gyrorestore.cleaner.Cleaner`, the `refine.RefineHead` NAFNet U-Net (width 32, encoders (2, 2, 2, 2), 4 middle blocks plus an FFT block, decoders (1, 1, 1, 1)), 12.8 M parameters, from scratch.
- **Inputs:** y, a clipped-pixel indicator (any channel ≥ 0.98) and the operator support.
- **Output:** ŷ = y + f(·), with the last conv zero-initialised (ŷ = y at init; unit test `tests/test_cleaner.py`).
- **No H or gyro input:** building H per sample cost 0.35 s on CPU in the smoke, and the smeared highlights are visible in y.

## Data (synthetic only)

- **Pool:** the §77p pool (400 train ids, 8 val ids, 256² crops, the §77p scene-leak guards against the eval crops), exact-gyro H.
- **y:** the GDN recipe (`exact_h.observe(kind="dataset")`: rsblur synthesis with saturation, the colour round trip and PG noise). A fresh draw per load for train; for val, 4 fixed draws per id (32 samples).
- **Target:** H x inside the support, avg_blur outside (the filled consistent observation, as §77o-b).
- **For the VM:** a slim pack of the pool (blur, H x and the continuous sat map in fp16, support), with a sha256 manifest.

## Training (Lightning; `training/configs/s77w/cleaner.py`)

- **Loss:** L1 of ŷ to the target on the support, clipped highlights included.
- **Optimiser:** AdamW, lr 4e-4, 500 warmup steps, cosine to 1e-6, batch 8, clip 0.5.
- **Length:** at most 20,000 steps, val every 500.
- **Early stopping** on val L1 with patience 6 (min_delta 1e-5).
- **Timer cap:** 2 h on the VM.
- **Checkpoint:** the best by val L1.
- **Hardware:** one Colab L4 (user, 19 Nov: "stop any local training now, and move them to VM"), after the user's go on a quote.
  - MPS smoke: 0.47 s per step at batch 8, so the L4 is expected at about 0.15 s per step, about 50 min for 20,000 steps.
  - Data: 9 ms per sample.

## Evaluation

**Synthetic:** the 51 §77o-b crops at 384², input 0 = Y (the GDN render) with the exact H. All chains are §77p (best-step=001400).
- **Arms:**
  - **P0:** §77p(y), mask support ∧ ¬light_y(y), blind σ of y (= x_phys).
  - **W:** §77p(ŷ), the same mask, blind σ of ŷ floored at 0.005.
  - **Wt:** §77p(ŷ), mask = support (trusting the cleaner's restored highlights), σ as W.
  - **Pc:** §77p(H x filled), the ceiling.
  - **gdn:** GDN on Y, with the seen caveat.
- **Primary:** W − P0 and Wt − P0, display PSNR with cluster bootstrap CI over the 11 groups.
- **Also:**
  - the share of the ceiling gap closed, (W − P0)/(Pc − P0);
  - y-space PSNR(ŷ, H x) vs PSNR(y, H x);
  - W − gdn and Wt − gdn, with the seen caveat (GDN trained on these crops; the cleaner did not);
  - the gyro-echo covariance, descriptive.
- **R20 arm choice (fixed rule):** of W and Wt, the one with the higher synthetic mean goes to R20. Both use the same cleaner, so the GDN-seen bias does not affect this choice.

**Real (primary):** R20, 20 scenes (§70 inputs, our H).
- **Gallery:** a three-way blind gallery: W* vs P0b (§77p at blind σ, floored) vs GDN cached. 4 catch items, sealed key, the best/ghost questions as §77p R20. Seeds "s77w-r20-items" and f"s77w-r20-key-{item}".
- **Reading:**
  - **Works on real:** W* best on ≥ 8/20, AND W* best more often than P0b (sign test on decisive items).
  - **GDN dominates:** GDN best on ≥ 15/20.
  - **Cleaner adds nothing on real:** W* best ≤ P0b best.
  - Ghost answers are reported next to best.

## Predictions

- **Synthetic:**
  - y-space PSNR(ŷ, H x) − PSNR(y, H x) ≈ +5 dB;
  - W − P0 ≈ +2.5 dB, Wt − P0 ≈ +3 dB;
  - about 40% of the ceiling gap closed;
  - W − gdn ≈ −0.5 (seen bias).
- **R20:** GDN still best on ≥ 15/20 (probability about 55%); W* ≥ 8/20 (about 25%).

## Cost

- **Training, one L4:**
  - expected: about 1 h including setup and upload, about 1.7 units;
  - worst case: (0.15 h pre-start + 2 h cap + 0.25 h backstop) × 1.7 ≈ 4.1 units.
- **Upload:** the slim pack, about 430 MB at about 1 MB/s, about 7 min, onto the VM before training. Code via `colab upload` of `git archive HEAD`.
- **Eval:** inference on the Mac (MPS), about 1 h synthetic and 20 min R20, unless the user wants it on the VM.

## Outputs

- **SSD:** `benchmarks/s77w-cleaner/{pack, train, eval, r20}`, with sha256 sidecars in shasum -c format.
- **Weights:** `~/thesis/weights/s77w-cleaner/`.

## Pack check (before any training)

- **Pack:** 409 files (408 ids plus the manifest), 488 MB, verified with `shasum -c`.
- **Targets:** pack vs pool max |Δ| ≤ 2e-4 (fp16).
- **y:** the noise-free synthesis agrees within 3.5e-4. The noisy y differs, because torch.poisson's consumption of the random stream depends on the exact rate values, so fp16 inputs draw another realisation from the same distribution.
- **Consequence:** training and val both read the pack, so they are consistent. The val draws are those of the pack.
