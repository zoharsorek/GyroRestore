# §77aa pre-registration: Poisson-TV/AdamW prox + pretrained DRUNet on R20 (19 Nov 2026)

This file is committed before any cited output.

**Request** (user, 19 Nov): `reports/CLAUDE_ADD_POISSON_TV_R20.txt`. It asks to add the new Poisson-TV/AdamW + frozen pretrained DRUNet configuration (8 stages; Codex's `src/gyrorestore/poisson_tv.py`, runner `examples/poisson_tv_drunet.py`) to the latest R20 table and gallery. Settings come from development calibration, never from R20.

## Method (as implemented; not changed here)

Each DPIR stage k minimises, over x ≥ 0 only:

  (1/s) Σ_M [Hx − y log(Hx + ε)] + λ_TV · TV_ε(x) + (β_k/2) ‖x − v‖²

- β_k = ρ_k/σ² (§77y convention); s = σ²/ȳ, a curvature surrogate, not a photon calibration; background 0.
- TV is channelwise isotropic and smoothed, with ε_TV = 1e-3.
- Optimiser: projected AdamW (weight_decay 0, moments reset each stage). It starts from v and stops at a projected KKT residual ≤ 1e-3, or at the step cap.
- After each stage, the frozen color DRUNet (gamma / noise-Jacobian wrap) is applied.
- R20 inputs follow §70: y, exact spatially varying H with geometric_support, data_support mask, σ = 0.03, 8-stage schedule.
- Tests: `tests/test_poisson_tv.py`, 4 pass.

## Mechanics smoke (scratchpad, never cited; MPS, 1 §77p val sample, 256²)

- TV 0: all 8 stages hit the 500-step cap. Final KKT 0.04–0.83 against the 1e-3 bar.
- TV 10: all 8 stages capped. KKT ≈ 20.
- Time: about 112 s per 256² sample per λ. R20 scenes are about 11.6× the pixels, so the estimate is about 20 min per scene at the cap, and **about 7 h for the 20 scenes**.
- **The configuration as delivered is a 500-step early-stopped AdamW, not a converged prox.** This is reported on every output, as in §77y.

## Selection (development only, never R20 or the eval crops)

- **Samples:** the §77p pool's 8 val ids, draw 0 only (the §77x seed (1, case, 0)), at 256². This makes 8 samples. A single draw rather than §77x's 4 is a cost choice.
- **Grid:** λ_TV ∈ {0, 1, 3, 10, 30}.
- **Fixed, not tuned:** lr 0.01, cap 500, KKT 1e-3 (the solver's documented defaults).
- **Score:** display PSNR on the central 160² ∧ support.
- **Rule:** λ* is the λ with the highest mean. C8 on the same samples is read from §77x's select.json, not recomputed.
- **Reported:** cap hits per λ.
- **Cost:** 40 runs × 112 s, about 75 min on MPS.

## R20 run (descriptive only)

- `examples/s77aa_ptv.py r20` runs the runner with λ* on all 20 scenes, one MPS subprocess at a time. Each scene keeps its own plan, results, hashes and source copies.
- A failed scene is moved aside, recorded, and not retried.
- **TV = 0 control:** on val only. It is not run on R20 (that would add 7 h). If λ* = 0, the R20 arm is the control itself.
- **Page:** a new page at `benchmarks/s77aa-ptv-r20/images/index.html`. The §77y R20 page and its files stay untouched; their images are copied.
  - Columns: y | C8 (§70 stored) | PRL | RL5 | **PTV** | P0B (ours) | GDN.
  - A per-scene table: completed, stages at cap, inner steps per stage, final-stage KKT, seconds.
  - No real PSNR, no NR metric, no rating, no reading rule.
  - The note keeps the σ mismatch (P0B uses blind σ; the others use σ 0.03).
- **Wording:** no improvement claim. Any decision needs the blind pairwise check (§77x X1).

## Provenance

- Codex's `poisson_tv.py`, `poisson_tv_drunet.py` and `test_poisson_tv.py` are committed with this prereg, because they are the method under test.
- The runner also copies its sources, with hashes, into every scene directory.

## Outputs

SSD `benchmarks/s77aa-ptv-r20/`: select.json, r20/<scene>/ (runner outputs), rows.jsonl and images/ (all with sidecars).

## Amendment AA1 (19 Nov, auditor; before any run)

- **σ matching:** selection on val uses σ = 0.03 fixed, the same objective R20 runs. The data/s weight is ȳ/σ² while λ_TV is absolute, so λ chosen at the blind σ would not transfer. The blind σ is recorded only.
  - Caveat: the §77x C8 reference on val used the blind σ, so it is not σ-matched.
- **Tie rule:** if the top two λ are within 0.1 dB, the smaller λ is taken.
  - Per-sample ranks are reported.
  - The selection is labelled "weak" if fewer than 6 of the 8 samples order the top two the same way.
- **Label:** "early-stopped AdamW (constant lr 0.01, cap 500, all stages at cap)".
  - Constant-lr Adam jitters around the optimum, so KKT 1e-3 is unreachable by design. The PRL inexact-solve confound applies here too.
- **Page note:** PRL is the Poisson, no-TV reference, but it uses a different solver (EM), so PTV − PRL mixes TV and solver effects.
- **Provenance:** this commit includes only the solver, runner, s77aa script, test and the validation/integration JSONs. The rest of the Codex backlog is left alone.
- **MPS use:** about 8.3 h (75 min + 7 h); §77z queues behind it.
