# §77ab pre-registration: penalised RL + learned residual + frozen pretrained DRUNet (19 Nov 2026)

This file is committed before any cited output.

**User (19 Nov):**
- "continue with RL+pretrained DRUNet and train the residual. I think the residual should inject it's output to the solver's output (sum or subtract) and only then the denoiser step. to sum this: solver -> residual -> denoiser."
- "the residual NN inputs (in inference) should be consistent or satisfy cases of real images, when we have no reference".

## Model (`src/gyrorestore/prl_residual.py`)

Per DPIR stage k (8 stages, `pnp.schedule(σ, 8)`):

  v_k → PRL prox (§77y, unchanged: TOL 1e-4, cap 500, no gradient) → z_k → z_k + R(f_k) → DRUNet(σ_k) → v_{k+1}

- **R:** one RefineHead (NAFNet U-Net, width 32, enc (1,1,2,2), mid 2), shared across stages. Its last conv is zero-initialised, so at init the chain is exactly §77y's PRL + pretrained DRUNet. Its output is a signed correction, which covers both "sum" and "subtract".
- **Denoiser:** the off-the-shelf color DRUNet (sha-checked), gamma wrap, **frozen**. Only R trains.
- **Inputs f_k:** z_k, y, the y-space residual M(y − H′z_k), the light mask (y ≥ 0.98), the data mask, GyroDeblurNet's 16-channel field of H′, and log σ_k.
  - The back-projected residual Hᵀ(·) is excluded: at convergence it equals β(z − v), so it is redundant.

## Inference-available inputs only (hard requirement, user)

Every feature is computed by the same code in training and on real images, from y and the model operator only.

| Input | Training | Real (R20) |
|---|---|---|
| H′ (solver, residual, field) | **perturbed** gyro: `perturb.sample(dr=True)`, the §77r machinery, `perturbed_share` 1.0 (perturb keeps its own ~20% clean draws) | §70's measured-gyro operator |
| y | the rendered GyroDeblurNet recipe (from the world's H) | the photo |
| data mask | support ∧ support(H′) ∧ ¬light_y(y) | §70 data_support = support ∧ ¬light_y |
| light channel | from y | from y |
| σ | blind estimate, floored at 0.005 | blind estimate, floored at 0.005 (**not** §70's 0.03) |

- The rendering H, the renderer's saturation mask and x are never inputs. x and the exact support are used for the loss only.
- `consistent_share` is 0: no y = Hx samples, since real images are never consistent.

## Training (`configs/s77ab/residual.py`, Lightning)

- **Data:** the §77p pool (the §77w corpus source): 400 train ids, 8 val ids (fixed draws, seed 1, same perturbation mixture), 256², one sample per step.
- **Loss:** the mean over the 8 stages of L1 to x on support ∧ the central 192.
  - PRL carries no gradient, so without a loss on every stage only the last stage's R would learn. The final image's loss is one of the 8 terms.
- **Optimiser:** AdamW, lr 2e-4, warmup 100, clip 0.5.
- **Stopping:** val every 100 steps, EarlyStopping on val image_l1 with patience 6, cap 1500 steps, 4 h wall cap.
- **Compute:** one Colab L4.
  - MPS smoke: about 45 s/step; L4 not yet measured.
  - A 10-step L4 smoke comes first and sets the expected quote.
  - **Worst case:** (0.15 h pre-start + 4 h cap + 0.25 h backstop) × 1.7 ≈ **7.5 units**. The user's go is needed.

## Evaluation (Mac, MPS)

**51 §77o-b crops, input 0** (GyroDeblurNet render, exact H; blind σ).
- **Primary:** RES − PRL in display PSNR, with a cluster bootstrap CI over the 11 groups and wins out of 51.
  - RES is better if CI low > 0, worse if CI high < 0; otherwise no difference is shown.
  - PRL is §77y's stored row (same inputs and code; repro-checked on 1 crop within 1e-4 dB).
- **Context:** C8, §77p P0 23.65, GyroDeblurNet 24.74 (it has seen these crops).
- **Secondary:** echo median per arm, and the count of crops where RES's echo is below PRL's.

**Perturbed-gyro check:** the same crops with a perturbed H′ (seeded, fixed now: `perturb.sample(dr=True)`, `Random(f"s77ab-eval-{case}")`). Reported as RES − PRL; descriptive.

**R20:** a labelled page in a new directory; the §77y and §77aa pages stay untouched.
- Columns: y | C8 (§70 stored) | PRL (§77y, σ 0.03) | RES (blind σ) | P0B | GyroDeblurNet.
- The note states the σ difference.
- No NR metric and no tuning. A decision needs the blind pairwise check.

## Next arm, decided now (user)

**§77ac:** fine-tune the DRUNet inside the PRL chain instead of CG. This is the §77p recipe with PRL, without R.
- It gets its own prereg, which states the same no-gradient-through-PRL, per-stage loss design and the same inference-available rules.

## Code

- **New:** `src/gyrorestore/prl_residual.py`, `training/lightning_modules/prl_residual_module.py`, `training/configs/s77ab/residual.py`, `tests/test_prl_residual.py`.
  - The test checks that the zero-init chain equals plain PRL, that R gets a gradient, and that the DRUNet stays frozen.
- **Moved, unchanged:** `prl_stage` into `gyrorestore/prl.py`, and `gdn_field` into `gyrorestore/gyrodeblur.py`. The examples re-export both; the §77y test passes.

## Amendment AB1 (19 Nov, auditor; before any training or eval)

- **Loss weights:** w_k ∝ k (sum 1) replaces the equal mean.
  - The early high-σ stages are DPIR intermediates, so the final stage dominates while early stages still get signal.
- **Collapse watch:** ‖R_k‖/‖z_k‖ per stage is logged at every val. If the final-stage ratio is below 1%, the run is reported as "collapsed".
- **Primary moved to the perturbed gyro.** It is now RES − PRL at the seeded eval perturbation (`perturb.sample(dr=True)`, `Random(f"s77ab-eval-{case}")`). PRL is recomputed at the same H′, since it is not in §77y's rows.
  - **Input 0 (exact H) becomes a non-inferiority guard:** RES − PRL must have CI high > −0.3 dB; otherwise the readout says "RES hurts when H is exact".
  - The training and eval perturbations come from the same distribution. This is in-distribution, an upper bound for real images.
- **Field coordinates:** the pool crops' homographies are the crop-conjugated ones (`hprime.crop_op`, "in the crop's pixel frame"). The displacement field at crop pixel p therefore equals the full-frame field at p + (top, left). R20's operator is full-frame, so there is no field shift.
- **Shared code:** the light mask (`exact_h.light_y`), the blind σ (`pnp.blind_sigma`, `exact_h.FLOOR`) and the light channel (`refine.SATURATED`, inside the model) are the same functions on R20 as in training.
  - R20's data mask is recomputed with them: geometric support ∧ ¬light_y.
  - The colour convention is the PRL chain's linear RGB, the same as §77y R20.
- **Caveat, FFT scale:** the FFT block sees 256² in training and full frames on R20.
  - **Preregistered fallback:** if R20 looks off, run R tiled (256² tiles, overlap 256 → stride 128, mean blending) and show both, labelled.
- **Power:** if early stopping fires before step 600, or the cap binds while val is still improving, the readout says "under-trained at cap", not "the residual doesn't help".
  - Batch stays 1: every sample has its own H, and gradient accumulation would add no samples per hour.
- **Repro after the code move:** `s77y_diag kkt` on crop 4923 matches §77y's rows to 0.0 dB; the §77y test passes.
- **Cost:** priced from the L4 smoke. Worst case = (0.15 + backstop) × 1.7, with backstop ≥ cap + upload + setup + sync. Training needs the user's go.

## Go (user, 19 Nov, verbatim): "go"

- **Quoted plan:** one L4, upload and setup, a 10-step timing smoke, then training on the same VM.
  - If the median step exceeds 20 s, the training is skipped.
  - Expected about 7.5 units, ceiling about 8.5: backstop 4.85 h + 0.15 h pre-start, × 1.7.
- **Job:** `jobs/s32_fast/job_s77ab.sh` with `s77ab.json`. The data is a slim fp16 copy of the pool (`hx` dropped) plus the gyro stream: `benchmarks/s77ab-residual/data.tar`.

## L4 timing smoke (19 Nov, 23:41–23:54; about 0.4 units)

- **Measured:** median 20.7 s/step over 6 train steps (11–27 s); peak memory 9.6 GB.
- **Gate:** the stop rule (> 20 s) fired as written. Training was not started, and the VM was released at JOB_DONE.
- **Outputs:** SSD `benchmarks/s77ab-residual/run/` (timing.log, job.log, with sidecars).
- **Implication:** about 690 steps fit in 4 h. That is above the auditor's 600-step under-training line, but thin. A relaunch needs a fresh user decision.

## Relaunch, option B (user, 20 Nov, verbatim): "B, go"

- **Change:** wall cap 4 h → **5 h** (`WALL "00:05:00:00"`, train timeout 305 min). Everything else is unchanged: cap 1500 steps, patience 6, same data, model and loss.
- **Timing gate:** kept as a pathology check only, raised to 30 s/step (at 30 s, 5 h still fits 600 steps). The 20.7 s measurement already priced this run.
- **Expected:** about 870 steps; about 9 units. **Ceiling:** (5.7 h backstop + 0.15 h pre-start) × 1.7 ≈ **10 units**.
- **Reading note (auditor, before training):** the 5 h wall cap, not the 1500-step cap, is the expected stop. If early stopping has not fired when the wall cap hits, the readout says "stopped by wall cap at step N, patience not exhausted → possibly under-trained", whatever N is. A FAIL then reads "residual not shown to help at this budget", never "doesn't help".
- **Sync:** the best checkpoint and metrics.csv must reach the SSD (run2/, with sidecars) before VM release; the watcher pulls all of /content/out at JOB_DONE.

## Relaunch B attempt 1 (20 Nov, 06:41–≈07:00; about 0.5 units): failed before training

- **Timing:** median 20.9 s/step, the same as before; the 30 s check passed.
- **Training:** stopped at start with `RuntimeError: a GPU run needs training.cost_cap`. The config carried `cost_cap: None`, and the runner checks it only on CUDA, so the MPS smoke could not catch it. No training step ran.
- **Fix:** the config now records the user's ceiling, `cost_cap {units 10, units_per_hour 1.7}` (record only; the runner builds no CostGuard from it). The other CUDA-only runner check, a dirty tree, does not apply: the VM's code is a git archive.
- **Outputs:** SSD `run2/` (job.log, timing.log, launch.json).

## Correction to attempt 1's fix (20 Nov, before any relaunch)

- `cost_cap` is **not** record only: `callbacks.build` turns it into a CostGuard.
  - Its step-100 gate projects the cost over all 1500 steps (21 s × 1500 ≈ 15 units > 10), so it would have stopped the 5 h wall-capped run at step 100.
  - Found in the §77ac MPS smoke (COST lines).
- **Now:** `cost_cap {units 8.7, units_per_hour 1.7, gate_step 1e9}`. The projection gate is off, because the Timer already bounds the run. The spend stop (8.7 u ≈ 5.1 h of training) sits just after the 5 h Timer, as a second guard.
- **Job:** a CUDA runner preflight on `smoke()` (6 steps, 2 val) runs between the timing step and the fit, timeout 10 min. Backstop 5.9 h, so the ceiling is (5.9 + 0.15) × 1.7 ≈ **10.3 units**. Outputs go to `run3/`.
- **Code:** `PrlResidual(prior, head, train_prior)`. The head kwargs are now a dict (shared with §77ac). The §77ab test passes unchanged in substance, and a §77ab MPS smoke reruns as a regression check.
- **Regression smoke** (MPS, never cited): runs cleanly. At the first val (step 2, warmup lr ≤ 6e-6) r_ratio/8 is 0.28 and val PSNR is 26.36. The pre-change smoke gave 26.31, so the behaviour is unchanged.
  - Pre-outro activations average |h| ≈ 1.4, and one Adam step at lr 1e-5 moves r by ≤ ~0.004, so this is early-warmup noise, not a scale bug. No lr change.
