# §77m pre-registration: the exact spatially varying H vs the version_0 global PSF (14 Nov 2026)

Committed before any restoration of the selected crops. This file goes into docs/019 as §77m once the
uncommitted 019 edits from other work are committed.

**User, 14 Nov:** "push it and run the measurement. for single kernel please use our version_0 psf,
via histogram of the displacement in the image plane". The auditor's F1 review of the paper's §5
asked for this measurement in place of the unmeasured "why exact is better" argument.

**Question.** On crops the size the restorer actually sees (384²), how much does the exact
spatially varying H gain over one global PSF, when y is made with H?

**Data (TRAIN only; nothing sealed).**
- GyroBlur-Synth TRAIN, restricted to ids with sharp frames on the SSD (1–5500).
- Scene blocks from `s_dev_split.segments`.
- Seeded selection, rng 770: 8 blocks with ≥ 8 ids each, 4 ids per block, 32 crops.
- Crop boxes are E1's gyro-only `crop_box` rule.
- `crops.json` and its sha256 sidecar are in `benchmarks/s77m-psf` on the SSD. They were selected from gyro and index files only.
- GyroDeblurNet is not involved, so "GDN saw TRAIN" does not apply.

**Observations.**
- (i) y = H x, made with the exact float64 MotionBlur (E1 rung i).
- (ii) y = H x + N(0, 0.005²), seeded by the case id, inside the support (E1 rung ii).

**Arms.** The restorer is the same in all three: `s73_b2.restore` "baseline", i.e. E1's 8-stage current8 (CG 1500 / rtol 1e-6, gamma DRUNet).
- `exact`: MotionBlur, the paper's H.
- `psf_v0` (**primary**): the version_0 global PSF. `histogram_psf(legacy_bins=True)` pools the displacement histogram over a 50×50 grid ±200 px around the crop centre, with trapezoid masses and the mid-exposure anchor, not recentred, in the 65-bin legacy convention. It is applied as a zero-boundary FFT convolution (`KernelBlur`).
- `psf_unit` (secondary): the same histogram with unit-pixel bins.
- All arms share y, one data mask (exact support ∧ PSF interior ∧ ¬light_y) and therefore one blind σ.
- Scoring is E1's central-192 scope: display PSNR primary, linear descriptive.

**Readings (all reported, none picked).**
- Δ = exact − psf_v0 and exact − psf_unit per rung: mean, median, wins/32.
- A paired cluster bootstrap over the 8 blocks (10k, rng 0).
- Unconverged-solve counts.
- The global PSF's relative model residual ‖(Hx − Cx)·M‖ / ‖(Hx − x)·M‖.
- The within-crop trajectory spread: max and median over a 9×9 grid of max_p |d_p(u) − d_p(centre)|, plus the centre path length.

**Prediction (written before the run).** Within a crop the spread is small. The smoke crop (TRAIN id 1000, not selected) has a 3.2 px max spread on a 46 px path. I predict:
- Δ(exact − psf_v0) on rung (i): positive in most crops, median between +0.3 and +2 dB;
- on rung (ii): smaller, median between 0 and +1 dB.

**Paper wording rule.** §5 "Why the exact operator is better" will report the measured Δ and CI, whatever it is.
- If the CI low is > 0 on rung (i), it reads "on 384² TRAIN crops, exact H beats the version_0 global PSF by X dB [CI]".
- Otherwise it reads "within a 384² crop the gain over a global PSF is not measurable at this n".
- Only 8 blocks, so the CI is coarse; the block sign count is reported alongside.

**Cost.** CPU only, so it cannot collide with MPS jobs. The smoke took 106 s per crop (exact 33–42 s, each PSF arm about 7 s), so 32 crops take about 57 min, with a worst case of 2 h. No GPU units are used.

**Outputs.** `rows.jsonl`, `claims.json` and their sha256 sidecars, in `/Volumes/PortableSSD/Zohar Research/benchmarks/s77m-psf/`.
