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
  - worst case: ~~(0.15 h pre-start + 2 h cap + 0.25 h backstop) × 1.7 ≈ 4.1 units~~, superseded by revision W1 (f): ≈ 4.5 units.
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

## Revision W1 (19 Nov, before any training): auditor fixes (a)–(f)

These supersede the sections above where they differ.

- **(a) Gyro field input.**
  - **Why it is needed:** inside the support the target is H x, while y is synthesised from the dataset's avg_blur. So δ also holds the avg_blur vs H x mismatch (§72's pasted moving objects, the blur model), which is not inferable from y without the camera motion.
  - **Change:** the cleaner now also takes GDN's 16-channel gyro field of H (`s71_phase0.gdn_field`, half resolution, nearest-upsampled), 21 input channels in total.
  - **Implementation:** the field is precomputed per id into the pack (exact H is fixed per id), so it costs nothing per load. At eval it comes from the same operator the chain uses.
  - The old pack without the field is kept as `pack-v1-nofield`, unused.
- **(b) Fixed R20 arm rule:** Wt goes to R20 only if the lower end of its synthetic Wt − W CI is > 0; otherwise W. This addresses the auditor's point that synthetic highlights are in-distribution for the cleaner's inpainting, while real highlights are where it deviates most.
- **(c) Prior work, unaudited:** the uncommitted Codex backlog, `docs/PROGRESS.md`.
  - **S85**, learned camera-consistent ("counterfactual H_cam X") measurement canonicalisers: "better canonical measurement MSE does not guarantee inversion quality; unit-bound clean HDR loses 1.157 dB mean".
  - **S82**, observation-only: +0.345 dB on noisy synthetic input.
  - **S90**, real20: no convincing real improvement.
  - These are cited as unaudited. §77w differs:
    - it trains to the filled H x of the exact gyro with the GDN recipe, from scratch with 12.8 M parameters;
    - it feeds the data term of the trained §77p chain;
    - σ is set from the cleaner's measured error.
  - The S85 lesson ("measurement MSE ≠ inversion") is why the primary metric is the chain's x-space PSNR, not the y-space PSNR.
- **(d) σ for W and Wt:**
  - **Primary:** σ_W = RMS(ŷ − H x) over the val support at the best checkpoint, computed once after training and before any eval, floored at 0.005. Reason: ŷ's error is structured, not white, and at the 0.005 floor the chain over-trusts it and rings.
  - **Descriptive:** the blind σ of ŷ (floored), reported alongside.
- **(e) Eval:**
  - **Input 0 is in-distribution for the cleaner** (same render, exact H), so W − P0 there is an upper bound, worded as such.
  - **Input p added, descriptive:** Y with the §77r eval H′, with the field of H′. R20 has H error the cleaner never saw, and this shows whether the gain survives it.
  - **Disjointness verified:** min |id gap| between the 408 pool ids and the 51 eval crops = 201 (> 200, the §77p guard; dHash per the §77p pool rule).
- **(f) Cost and guards:**
  - **VM backstop:** ≥ 2.5 h from VM start (training cap 2 h; upload, setup and the checkpoint sync to the SSD fit inside). Worst case (0.15 + 2.5) × 1.7 ≈ 4.5 units; expected about 1.7.
  - **Data workers:** num_workers 4.
  - **GPU utilisation:** logged by `nvidia-smi` every 5 s for the run. If the mean over the first 200 steps is < 70%, it is reported, with no relaunch. CostGuard's gate checks are chain-specific, so it is not used here.
- **Gallery:** the key's sha256 is committed into this prereg before the gallery is shown.
