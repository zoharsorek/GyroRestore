# Protocol 014 — re-specified uncertainty comparison

Frozen 20 September 2026, before any re-run. This protocol fixes the fixture configuration
and sample sizes for a repeat of Protocol 001's `none` / `diagonal` / `structured`
comparison. It changes no code, authorises no quality claim, and does not revise Protocol
001's outcome, which stands as recorded.

## Why a re-specification

Protocol 001 recorded structured covariance losing 5.043 dB to diagonal, and that number
has been read as evidence against the structured-uncertainty hypothesis. Three measurements
made since say it does not settle the question. None of them show structured covariance is
a better model; each removes a reason to believe the recorded comparison tested it.

1. **The fixture residual was near-white at the configured noise level.** At
   `noise_std=0.01`, lag-1 spatial autocorrelation is 0.088 (dx) and 0.112 (dy), and 87.2%
   of residual energy is injected i.i.d. noise. Diagonal covariance is close to optimal in
   that regime by construction. The renderer is not at fault: it uses NumPy closed-form
   projection with 129 dense samples against the operator's 8, as `synthetic.make_example`
   documents, so it is genuinely independent of the operator under test, and the mismatch
   it produces is correlated at 0.751/0.837 when isolated. The configuration drowned it.
2. **The two arms carry identical total observation variance.** `LowRankNoise.diagonal()`
   returns `variance + modes.square().sum(0)`, so `diagonal` and `structured` differ only in
   whether 0.19–0.62% of the same total sits on the diagonal or in a rank-7 term. Adding
   that energy costs 0.442 dB (`none` to `diagonal`); redistributing it was recorded as
   costing 5.043 dB.
3. **The divergence is not a wiring defect, and its mechanism is unknown.** The
   zero-uncertainty limit holds end to end — `tests/test_experiment.py` now asserts a
   structured arm with zero modes reproduces `none` exactly, which is Protocol 001's
   Covariance acceptance row applied where the experiment runs rather than only where the
   algebra lives — and `apply` symmetry, the VJP
   against the operator adjoint, and CG budgets from 6 to 200 steps are all clean. The
   training divergence (66.7 / 65.0 / 30.3% improvement) is real and unexplained. No
   mechanism is claimed here.

## Frozen criterion, stated before the value

**Select `noise_std` to minimise the distance between the fixture's residual
autocorrelation and the measured real-data value, subject to the sensor-noise term
remaining non-degenerate at 1% or more of residual energy.**

The target is external to the comparison: it is a property of the observation, measured on
GyroBlur-Synth *training* cases before any fixture value was considered, and it cannot
favour either arm. Target: lag-1 autocorrelation dx 0.81, dy 0.83, from `H x_true - y` over
valid support. Magnitude reference: the same training cases give a forward-residual floor
of 0.01381 to 0.05952, median 0.02519, across 40 cases.

An alternative criterion — matching the fraction of residual energy the rank-7 mode subspace
can capture — was proposed and measured rather than dismissed. It selects the same value.
That agreement is recorded because it is the strongest available objection to the criterion
above, and it did not change the outcome.

## Frozen values

| Parameter | Value | Basis |
|---|---|---|
| `noise_std` | **0.0005** | The criterion selects it: acf 0.731/0.816, noise share 1.7%. The only swept value within 0.08 of the dx target that keeps noise share above 1%. |
| `eval_samples` | **400** | Paired 95% half-width 0.099 dB at the observed sd, resolving Protocol 002's −0.20 dB margin for any true sd up to 2.03 dB. |
| `train_samples` | **16** | Unchanged. Nothing measured implicates it; changing an unimplicated parameter inside a freeze is scope creep. |
| `size`, `width`, `stages`, `cg_steps`, `learning_rate`, `initial_beta` | unchanged | As Protocol 001. |

Sweep supporting the `noise_std` choice, 32 seeds, masked to valid support:

| `noise_std` | residual rms | acf dx | acf dy | noise share |
|---|---:|---:|---:|---:|
| 0.01 | 0.01071 | 0.088 | 0.112 | 0.872 |
| 0.005 | 0.00631 | 0.249 | 0.291 | 0.627 |
| 0.003 | 0.00485 | 0.417 | 0.476 | 0.382 |
| 0.002 | 0.00428 | 0.543 | 0.613 | 0.218 |
| 0.001 | 0.00389 | 0.680 | 0.761 | 0.066 |
| **0.0005** | **0.00378** | **0.731** | **0.816** | **0.017** |
| 1e-05 | 0.00374 | 0.751 | 0.837 | 0.000 |

`1e-05` is marginally closer to the target but has zero sensor noise, failing the
non-degeneracy clause.

### Why 400 and not 100

The paired standard deviation of `structured - diagonal` is 1.010 dB, but it comes from
four examples, so it is itself known only to within a factor of 6.6: its 95% confidence
interval is 0.572 to 3.766 dB. The sample size required for a 0.20 dB half-width across
that interval runs from 34 to 1365. Sizing at the point estimate would give roughly a
coin-flip chance of being underpowered for the margin Protocol 002 declares. At 24×24 on
CPU the cost is negligible, so the binding constraint is statistical; 400 covers true
standard deviations up to 2.03 dB.

**No optional stopping.** If the achieved half-width exceeds 0.20 dB, report the margin as
unresolved. Do not add samples after seeing the result.

## Declared limitations

These are part of the freeze. A result from this configuration must be reported with them.

1. **The fixture cannot reach real data's dx correlation.** Its ceiling at zero noise is
   0.751 against a real 0.81. The frozen configuration approaches the real regime; it does
   not reproduce it. dy matches well (0.816 against 0.83); dx falls short by 0.08.
2. **The frozen configuration is a favourable regime for structured covariance, not a
   representative one.** At `noise_std=0.0005` the rank-7 mode subspace captures 97.2% of
   residual energy, against a 1.59% random-subspace baseline at the same rank — 7
   dimensions out of 440 valid pixels. Almost the entire error lies exactly in the space
   the method can represent. Note the direction of this problem is opposite to the one at
   0.01, where only 27.4% was capturable. A structured win here is **necessary but not
   sufficient** evidence for the hypothesis, and must not be reported as sufficient. The
   corresponding share for real GyroBlur residual is unknown and is not measurable with what
   exists, since no parameter covariance is defined for real cases.
3. **The noise-to-model-error balance is unmatched.** At 0.0005 the fixture is 98.3% model
   error. Real data's balance is unknown. Matching autocorrelation while leaving this
   unmatched is a limitation of the same kind as the dx ceiling.
4. **The standard deviation used for sizing was measured on a 5 dB effect** and may not
   characterise a small one. `eval_samples=400` does not fix this; it is the only paired
   estimate available.
5. **`train_samples=16` is untested rather than validated.** The one open question from the
   Protocol 001 comparison is optimisation dynamics, to which training size is plausibly
   relevant. It is left unchanged because nothing measured implicates it, not because it has
   been shown adequate.

## What this protocol does not authorise

No change to `synthetic.py`'s renderer, `uncertainty.py`'s algebra, or the model. No quality
claim, no near-SOTA claim, and no statement about real-camera or benchmark performance. No
revision of Protocol 001's recorded outcome, which stands. A structured win under this
configuration establishes only that the method can exploit correlated observation error when
that error lies substantially in its representable subspace — limitation 2 bounds what
follows from it.

Protocol 001's results are retained unchanged. This protocol adds a separately labelled
comparison; it does not replace one.
