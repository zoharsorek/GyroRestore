# §77m-b pre-registration: splitting §77m's gap (15 Nov 2026)

This is committed before any output on the 32 crops. It goes into docs/019 as §77m-b, beside §77m.

The auditor recommended it on 15 Nov. §77m's exact − psf_unit gap (+3.65 dB) bundles three things that the comparison could not separate:
- spatial variation;
- the ±200 px pooling;
- nearest-bin sub-pixel placement.

Until this lands, §5 keeps the auditor's W2 wording and does not say "spatial variation alone". The user's go comes from 14 Nov: "and if there're additional experiments, towards our goal - go ahead!". The run is local, on CPU, and its readings will be used in the paper.

**Data.** §77m's 32 TRAIN crops (`benchmarks/s77m-psf/crops.json`, 8 blocks), with the same y = Hx and the same N(0, 0.005²) noise seeded by case. The restorer is `s73_b2.restore` "baseline". Scoring is the central-192 scope, with display PSNR as the primary metric. Nothing sealed is touched, and GyroDeblurNet is not involved.

**Arms.** All arms run in this one run on one common mask: exact support ∧ every PSF interior.
- **psf_v0 and psf_unit:** §77m's two PSF arms, recomputed here. Their disagreement with the §77m rows is reported as `repro_max_abs_db`.
- **centre_bilinear:** the exact h's displacement at the crop centre (C//2, C//2), with the trapezoid masses and the same anchor, bilinear-splatted. This is H itself at the centre pixel. Every crop asserts it agrees to < 1e-4; the smoke gave 8.8e-10.
- **pool_bilinear:** psf_unit's 50×50 grid pool over ±200 px, with each displacement's mass split bilinearly over its 4 neighbouring kernel pixels instead of rounded to the nearest one.
- **Radius:** the new kernels use psf_unit's radius, so every PSF arm has the same interior. The common mask then equals §77m's.

**Contrasts** (Δ display PSNR, for rung (i) noise-free and rung (ii) noisy). Each reports mean, median, a cluster CI over the 8 blocks (10k resamples, rng 0), wins out of 32 and blocks positive out of 8.
1. **Spatial variation (primary):** exact − centre_bilinear.
2. **Sub-pixel placement:** pool_bilinear − psf_unit.
3. **Pooling:** centre_bilinear − pool_bilinear.

**Prediction.** It was written after a one-crop smoke on TRAIN id 1000, which is not in the set. On that crop, exact = 27.0, centre_bilinear = 23.1, pool_bilinear = 21.4 and psf_unit = 21.4, so I disclose that the smoke informs the prediction. On rung (i) I predict these medians:
- spatial: +2 to +5 dB;
- sub-pixel: −0.5 to +0.5 dB;
- pooling: +0.5 to +3 dB.

Rung (ii) is expected to be within 0.5 dB of rung (i).

**Paper wording rule (§5).** It applies to each contrast on rung (i).
- If the CI low is > 0, the paper reports it as "X dB [CI]" under its name.
- If the CI straddles 0, it reads "not measurable at this n".
- If the CI high is < 0, it is reported as a reversal.

"Spatial variation" may be named in §5 only from contrast 1. The inverse-crime caveat (W1) and the TRAIN/8-block/not-real caveat stay as written.

**Cost.** CPU only. The smoke took 187 s per crop (exact 48–64 s, each PSF arm about 9 s), so 32 crops are expected to take about 1.7 h, worst case 3.5 h. It runs alongside the MPS oracle run; no second MPS job is started. No GPU units are used.

**Outputs.** `rows.jsonl`, `claims.json` and their sha256 sidecars, in `/Volumes/PortableSSD/Zohar Research/benchmarks/s77mb-psf/`. The smoke row is in `s77mb-psf-smoke/`.
