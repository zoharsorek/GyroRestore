# 018 lean pilot: smoke spec and pre-launch tests

The order for every launch is fixed:

1. this spec is reviewed by thesis_auditor;
2. local tests L1–L10 pass (CPU or MPS on the Mac, seconds to minutes);
3. the GPU smoke runs;
4. the pilot runs only if every S-check passes.

A failure of any check stops the run. Whoever is running it explains the failure before
anything is relaunched.

## Local tests (before any GPU launch)

| id | test | catches |
|---|---|---|
| L1 | the DoD checker on synthetic reports: each gate driven to PASS and to FAIL; missing keys, empty lists, NaN; cap at, just below and just above | checker wiring (a broken checker fails the run as DOD_FAIL) |
| L2 | `full_scale_units` as a pure function, against a hand-computed value | the 12 Oct unit bug (12,302 printed) |
| L3 | unchecked CG past convergence: frozen (identical at 40, 300 and 1000 steps); matches checked CG on a float32 blur system at 300 steps | the 12 Oct CG 300 replay at 5.2 dB |
| L4 | the mask cache: save/load round trip, keyed by the train-id list; a mismatched id list is refused | stale or wrong masks |
| L5 | `--lean`: every dev pass is the 150 subset, and the subset equals the committed `reports/u018-subset150.json` | dev drift |
| L6 | the projection stop fires above the cap, not at or below it | an over-budget run |
| L7 | sample seeding: different indices give different crops and noise; reruns are identical; num_workers 0 and 2 are identical | repeated draws across workers |
| L8 | crop mask: a synthetic pose whose paths leave the crop makes the crop-operator mask differ from the cropped full-frame mask; the data-term assert fires on the wrong mask | data term on invalid pixels |
| L9 | context guard: an out-of-range context gives σ factors in [0.5, 2] using the recorded clip; a checkpoint round-trips the MLP, DRUNet and lo/hi | extrapolation; lost clip range |
| L10 | an end-to-end MPS dry run of the real `u018_pilot.py --dry-run` (64² crops, 2 iterations, CG 2, 16 train images, 6 samples, 2 dev cases), then the real DoD checker in `--dry-run` mode on its report (wiring and formulas, not values) | key/JSON wiring, device code paths |

## GPU smoke (L4): `--lean --samples 200 --dev-limit 8 --cg-check 2`

Each check states the expected value or range, and what a failure means. The S0(a) cases come
first in the 8 dev cases.

| id | check | expected | failure means |
|---|---|---|---|
| S0 | repo and data SHAs; `tests/` pass on the VM | exact | broken upload or environment |
| S1 (G1, G1b) | init, 2/3 and end passes, criterion, coverage, projection all present; not stopped; [lo, hi] recorded and finite | present | wiring bug |
| S2 (G2) | every dev PSNR finite | finite | numerical bug |
| S2b (G2b) | per-step losses finite; second-half mean ≤ 1.5 × first half. The first-step loss and the identity-input loss are report-only (auditor: untrained DPIR can sit near the input) | as stated | divergence |
| S3 (G3) | each dev blind σ equals S0(a)'s `noisy_sigma` | relative 1e-4 | the dev synthesis is not S0(a)'s |
| S3b | the init mean on the 8 smoke cases reproduces the two earlier smokes | 19.120 ± 0.01 dB | non-determinism or a changed code path |
| S4 (G4) | the untrained model at CG 300 (frozen unchecked CG) against S0(a) DPIR floor3 CG 300, on 2 cases | ±0.1 dB | train/eval solver mismatch |
| S5 (G5, G5b) | training a, b fallback share ≤ 0.10; dev context medians inside the training [lo, hi] | as stated | context shift |
| S6 (G6) | measured full-scale lean cost (15k samples, 450 dev cases), steady-state rate (first 25 % of the smoke samples excluded); masks loaded from the cache | ≤ the user's cap (6 units) | over budget: goes to the user |
| S7 | train s/sample (steady); dev s/case | 0.18–0.72; 9–14 | the cost model is wrong: stop and explain |
| S8 | cached masks: 3 random images recomputed on the VM equal the loaded ones | exact | stale cache |

- **S9 (persistence):** the end (or stopped) checkpoint and report.json are copied to Drive
  (`--persist`). The checkpoint is SHA-verified and reloaded into a fresh model, state equal,
  BEFORE the VM is released.
- **S10 (init reuse):** the untrained dev pass is cached (`--init-cache`, keyed by the code
  sha, the dev ids, the iterations and the CG steps) and reused by every arm (A3 (a)).

Units use the measured L4 rate plus 10 % (1.7 units/h; `colab usage` showed 1.54/h), recorded
in each report.

**Found by the local tests before any GPU run (13 Oct):**
- unchecked CG drifted past convergence (L3; fixed: freeze);
- the cost formula's unit bug (L2);
- crops smaller than the motion path crash the sampler (L10 at 64²). At 128² none are
  expected: the maximum clean path is 85 px. As a guard, positions are redrawn (20), then the
  sample is skipped and counted.

**Local MPS smoke, 13 Oct (the real smoke settings, 300 train images):**
- **Passed:** G1, G1b, G2, G2b, S3b (19.118 vs 19.120 on the L4), G4 (CG 300 against S0(a)
  +0.001 dB: the freeze fix works on real data), G5, G5b, S8 and S9.
- **G6 and S7 failed as expected:** they measure the Mac's speed (0.90 s/sample, 21.8 s/case),
  not the L4's.
- **G3 failed narrowly on 2 of 8 cases** (relative 3.5e-4 and 4.4e-4). The input is the same
  CPU synthesis. The valid-region mask is computed on the device, and MPS rounds differently
  from CUDA at a few boundary pixels. On the L4, G3 passed exactly. G3's 1e-4 is therefore a
  CUDA gate; MPS runs are expected to deviate by up to about 5e-4.
