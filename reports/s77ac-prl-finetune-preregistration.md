# §77ac pre-registration: penalised RL + fine-tuned DRUNet (20 Nov 2026)

This file is committed before any training or cited output. It is the arm decided in §77ab.

**User (19 Nov):** "next arm would be finetuning DRUNet with RL instead of CG".
**User (20 Nov):** "meanwhile, preregister the DRUNet finetune with RL arm".

## Question

§77y showed that swapping CG for penalised RL (PRL) under the frozen pretrained DRUNet gains +1.10 dB on the 51 crops (22.12 vs C8 21.02).
§77p showed that fine-tuning the DRUNet inside the CG chain gains much more (P0 23.65).

Does the same fine-tuning on top of PRL add to PRL's gain, and does it close the gap to GyroDeblurNet (24.74 on these crops, which it has seen)?

## Model

Per DPIR stage k (8 stages, `pnp.schedule(σ, 8)`):

  v_k → PRL prox (§77y, unchanged: TOL 1e-4, cap 500, **no gradient**) → z_k → DRUNet_θ(σ_k) → v_{k+1}

- **DRUNet_θ:** one colour DRUNet shared by the 8 stages, initialised from the KAIR checkpoint (sha-checked) and **trained**. It uses the gamma wrap (`gamma_denoise`, σ_map off), as in §77y and §77ab.
- **No residual head and no schedule MLP.** ρ_k and σ_k come from the fixed DPIR schedule, as in §77y, so the only change from §77y is θ.
  - §77p's schedule MLP is left out on purpose: it would add a second change.
- **Code:** a `train_prior` flag on `gyrorestore.prl_residual.PrlResidual`, with the head optional, so the forward pass and the per-stage PRL call are §77ab's line for line.
  - The prior is put in train mode with requires_grad; DRUNet has no BatchNorm, so train and eval mode give the same output.

### Gradient path

PRL carries no gradient, and stage k+1's PRL starts from v_k.detach(). So each stage's DRUNet call gets gradient only from its own loss term.

The training signal is therefore "denoise this PRL output at σ_k toward x", per stage. This differs from §77p, where gradients ran through 20 CG steps and all 8 stages.

## Inference-available inputs only (same rules as §77ab)

| Input | Training | Real (R20) |
|---|---|---|
| H′ (PRL) | **perturbed** gyro, `perturb.sample(dr=True)`, `perturbed_share` 1.0 | §70's measured-gyro operator |
| y | GyroDeblurNet's recipe, rendered from the world's H | the photo |
| data mask | support ∧ support(H′) ∧ ¬light_y(y) | support ∧ ¬light_y |
| σ | blind, floored at 0.005 | blind, floored at 0.005 |

- `consistent_share` is 0. The rendering H and x are never inputs; x and the exact support are used for the loss only.

## Training (`configs/s77ac/finetune.py`, Lightning)

- **Data:** §77ab's exactly: the §77p pool (400 train / 8 val ids, fixed val draws, seed 1), 256², one sample per step, the slim pool on the VM.
- **Loss:** Σ_k w_k L1_k to x on support ∧ the central 192, with w_k ∝ k (§77ab AB1).
- **Optimiser:** AdamW at lr 1e-5 (§77p's prior lr), warmup 100 then cosine, clip 0.5, weight decay 0.
- **Stopping:** val every 100 steps, EarlyStopping on val image_l1 with patience 6, cap 1500 steps, wall cap 5 h.
  - The wall-cap reading note from §77ab applies: stopped by the wall cap with patience not exhausted reads as "possibly under-trained"; a FAIL then reads "not shown to help at this budget".
- **Compute:** one L4, on the same job and infra as §77ab (`job_s77ab.sh` generalised, or a copy). PRL dominates the step (§77ab: 20.9 s), and the DRUNet backward should add little.
  - **Mandatory:** a CUDA preflight. The runner is run on 2 steps with `--device cuda` before the full fit, so CUDA-only runner checks (the §77ab `cost_cap` failure) surface at about 1 minute.
  - **Quote:** given to the user after §77ab, priced from §77ab's measured pace. Expected and worst case, as usual; the user's go is needed.

## Evaluation (Mac, MPS; §77ab's protocol)

**Primary: FT − PRL** at the seeded perturbed H′ (`perturb.sample(dr=True)`, `Random(f"s77ab-eval-{case}")`) on the 51 §77o-b crops.
- Display PSNR, central-192 scope; cluster bootstrap over the 11 groups, 10k draws, rng 0; wins out of 51.
- FT is better if CI low > 0, worse if CI high < 0; otherwise no difference is shown.
- PRL is recomputed at the same H′ (the §77ab eval rows, shared).

**Guard: input 0 (exact H).** FT − PRL must have CI high > −0.3 dB; otherwise the readout says "fine-tuning hurts when H is exact".

**Descriptive:**
- FT − RES (§77ab), if §77ab has trained. The two learned components (residual head vs prior) on the same chain.
- FT vs §77p P0 (23.65, exact H). This mixes the solver, training at H′ vs H, and supervision through CG vs per stage, so it is context only.
- **Prior drift:** ‖θ − θ0‖/‖θ0‖.
- **CBSD68 prior-preservation flag:** FT's DRUNet vs pretrained as a plain denoiser at σ 15/25/50. Descriptive; it is not a gate.

**R20:** a labelled page in a new directory.
- Columns: y | C8 | PRL | RES (if trained) | **FT** | P0B | GyroDeblurNet. The σ differences are stated.
- No NR metric and no tuning. A decision needs the blind pairwise check.
- The tiled fallback (256² tiles, stride 128) is preregistered as in §77ab AB1.

## Decision (fixed now)

- **GO to R20 blind check:** FT − PRL CI low > 0 at H′, and the input-0 guard holds.
- **Joint arm (PRL + residual + fine-tuned prior):** considered only if FT and RES both pass. It gets its own prereg.
- **No difference / worse:** "fine-tuning the prior inside PRL is not shown to help at this budget", subject to the under-training note.
- **Stopping question (user's rule):** if FT and RES both fail, and both are adequately trained (early stopping fired, or plateaued val), that is evidence against learned components on the PRL chain closing the real-image gap. It is weighed together with the R20 blind result.

## Prediction (before any output)

- FT − PRL ≈ +0.8 dB at H′ (less than §77p's P0 − C8 ≈ +2.6, because there is no gradient through the solver and the H′ is perturbed).
- Guard holds. Drift ≈ 1–3%. CBSD68 drop under 0.3 dB at σ 25.

## Outputs

- SSD `benchmarks/s77ac-prl-finetune/` (run logs, metrics.csv, best checkpoint, eval rows, R20 page; sidecars).
- Weights go to `~/thesis/weights/s77ac-prl-finetune/`.

## Amendment AC1 (20 Nov, auditor; before any code or run)

- **lr:** 1e-5, no grid. A val grid would mean 3+ runs at about 10 units each. Per-stage gradients give θ the sum of 8 terms, a magnitude comparable to §77p's.
- **Drift guard:** if ‖θ − θ0‖/‖θ0‖ exceeds about 10% at the first val, it is reported. No relaunch without the user.
- **Schedule MLP:** stays out (one change). FT vs P0 is descriptive only: P0 differs in three ways (CG data step, through-solver gradients, schedule MLP).
- **CBSD68: the user decides.** It is recorded as fetched for this prior-preservation flag, but also as sealed (11 Nov). The question goes into the go request.
  - Default if unanswered: the flag runs on the 8 §77p val ids' sharp x at σ 15/25/50, labelled "in-domain prior check, not OOD".
- **PRL stop rule:** identical in training and eval (TOL 1e-4, cap 500), and unconverged by design. FT therefore learns to clean partially solved PRL iterates.
- **Stopping-question wording:** "both fail" counts only if early stopping fired in both runs. It is then written as "evidence toward the user's stopping question", never as meeting the condition. A wall-cap stop with patience left reads "possibly under-trained".
- **Scheduling:** §77ab and §77ac are independent, so parallel L4s are allowed. The go request offers parallel vs sequential, with each run's ceiling and the sum (about 20 units).

## Code and smoke (20 Nov, before any GPU run)

- `PrlResidual(prior, head=None, train_prior=True)`. The module logs `val/prior_drift`. Config: `configs/s77ac/finetune.py` (§77ab's config, head None, train_prior, lr 1e-5).
- **Test:** at init (an identity prior) the fine-tune chain equals plain PRL to 1e-6, and the prior gets a gradient.
- **MPS smoke** (never cited): 6 steps run cleanly; drift 3e-5; 32.6 M trainable parameters.
- **Job:** the shared `job_s77ab.sh`, with `jobs/s32_fast/s77ac.json` (config module, SSD `s77ac-prl-finetune/run`) and the same CUDA preflight. Ceiling ≈ 10.3 units.
