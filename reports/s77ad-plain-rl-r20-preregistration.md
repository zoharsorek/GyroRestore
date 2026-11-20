# §77ad pre-registration: plain RL (no denoiser) column on R20 (20 Nov 2026)

This file is committed before any cited output.

**User (20 Nov):**
- "please add R20 one more method - H + RL without denoiser."
- "go ahead, add another column with plain RL on R20".

The user did not answer the iteration-count question, so the default proposed to the user applies: the count is chosen on dev val.

## Method

Plain masked Richardson–Lucy with the gyro operator, and no denoiser at any point:

  x ← x · Hᵀ(M y / Hx) / Hᵀ M

- **Code:** `s77x_rl_sweep.richardson_lucy`, unchanged. Pixels with coverage below 0.1 × max keep their value (§77x border fix). x and y are clamped ≥ 0, as in §77x.
- **Start:** x₀ = y.
- **H and M:** as for the other arms on each set (below).
- **No σ:** there is no denoiser, so no noise level is used.
- **Iteration count N:** the only setting. Plain RL is semi-convergent: it sharpens, then amplifies noise and ringing.

## Selecting N (dev only; never R20 or the 51 eval crops)

- **Samples:** the §77x samples: the §77p pool's 8 val ids × 4 fixed GDN-recipe draws (seeds (1, case, k)), 256², exact H, data mask support ∧ ¬light_y. That is 32 samples.
- **Grid:** N ∈ {10, 20, 50, 100, 200}. One run of 200 iterations is read out at each grid point.
- **Score:** display PSNR on the central 160² ∧ support, as in §77x.
- **Rule:** N* = the highest mean. If the top two are within 0.1 dB, the smaller N is taken.
- **Reported:** the mean curve over all grid points, plus §77x's C8 and RL5 means on the same samples for context. Rank agreement of the top two is also reported; "weak" means fewer than 22/32 order them the same way.

## R20 run (descriptive only)

- **Inputs:** the 20 scenes with §70's inputs: y, the measured-gyro H (poses, masses), and the data_support mask. The same H and mask are used as for C8, PRL and RL5 on the §77y page.
- **Output:** plain RL at N*, saved as display-encoded `RL.png` with a sidecar.
- **Page:** a new directory, `benchmarks/s77ad-rl-r20/`. The §77y page's images are copied in and the §77y page is left untouched.
  - Columns: y | **RL (no denoiser, N*)** | RL5 | C8 | PRL | P0B | GDN.
  - The note states N* and how it was chosen, and that plain RL has no prior and the others do.
  - The σ note is carried over: P0B uses the blind σ, and the others (except plain RL) use σ 0.03.
- No rating, no NR metric, no reading rule. Nothing is tuned or chosen on R20.

## Expectation (before any output)

- On val, N* is around 20–50.
- On R20, plain RL is sharper than y but noisy, with ringing at edges and saturated lights. Gyro errors show as echoes, as in the other model-based arms.

## Cost

- MPS. Selection: 32 samples × 200 iterations, a few minutes.
- R20: 20 scenes × N* iterations at full resolution, about 10–30 min.
- One MPS job at a time.

## Outputs

SSD `benchmarks/s77ad-rl-r20/`: select.json, rows.jsonl, images/ with index.html, and sidecars.

## Amendment AD1 (20 Nov, before any R20 output)

- **First selection:** grid {10, 20, 50, 100, 200}. N* = 10, at the grid's lower edge: the mean falls monotonically (22.76, 21.82, 19.61, 17.68, 15.82 dB), and 28/32 samples order 10 > 20.
  - A boundary optimum is not a selection. Kept as `select-grid1.json`.
- **Change:** the grid becomes {1, 2, 3, 5, 7, 10, 20, 50}, with the same rule, tie and weak threshold. y itself (N = 0) is reported for context.
- **If N* is again at the lower edge (1):** that is reported as "plain RL does not beat ~1 iteration on dev", and the R20 column uses N = 1 with that note.
