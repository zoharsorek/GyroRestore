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

**The criterion is applied over the enumerated sweep tabulated below, not over a continuum.**
A finer grid contains a nearer point: `noise_std=0.0004` gives acf dx 0.738, a distance of
0.072 against 0.0005's 0.079. It is not selected, and the reason is the non-degeneracy clause
rather than the distance. At 0.0004 the noise share is 1.1% under this document's definition
(sigma squared over mean residual energy over valid support) and 1.4% under an alternative
that normalises differently — it clears the 1% floor under both, but by a margin smaller than
the disagreement between the definitions. 0.0005 clears it unambiguously at 1.7-2.2%. A frozen
value should not sit where a definitional choice decides compliance.

An alternative criterion — matching the fraction of residual energy the rank-7 mode subspace
can capture — was proposed and measured rather than dismissed. It selects the same value.
That agreement is recorded because it is the strongest available objection to the criterion
above, and it did not change the outcome.

## Frozen values

| Parameter | Value | Basis |
|---|---|---|
| `noise_std` | **0.0005** | The criterion selects it: acf 0.731/0.816, noise share 1.7%. The only swept value within 0.08 of the dx target that keeps noise share above 1%. |
| `eval_samples` | **400** | Paired 95% half-width 0.099 dB at the observed sd, resolving the +0.30 dB superiority margin for any true sd up to 3.05 dB, and the 0.20 dB noninferiority margin up to 2.03 dB. |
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
coin-flip chance of being underpowered for the margins Protocol 002 declares. At 24×24 on
CPU the cost is negligible, so the binding constraint is statistical; 400 resolves the
+0.30 dB superiority margin for true standard deviations up to 3.05 dB, and the tighter
0.20 dB noninferiority margin up to 2.03 dB.

**No optional stopping.** If the achieved half-width exceeds 0.20 dB, report the margin as
unresolved. Do not add samples after seeing the result.

## Decision rule, frozen before the run

Fixing the configuration without fixing the interpretation freezes only the easy half. The
following is committed in advance; none of it may be revised after seeing a result.

**Hypothesis.** Protocol 002's *optional uncertainty hypothesis*, restated for this fixture:
structured covariance (`M3`) improves over the matched diagonal control (`M2`, defined there
as "diagonal uncertainty with identical marginal variance to M3") by at least **0.30 dB mean
paired PSNR**, with a paired 95% lower confidence bound above zero, while also meeting the
**0.20 dB noninferiority** condition Protocol 002 states alongside it. The two are a
conjunction in the source and are treated as one here: both must hold.

Protocol 002 specifies its 0.30 dB on "the predefined moderate-corruption aggregate". This
protocol reuses that margin on a single uncorrupted fixture configuration, which is a
different evaluation object. Reusing a declared project margin is preferable to inventing one
for this run, but the number was not derived for this fixture and should not be read as
though it were.

**Metric.** Mean paired PSNR in dB over the valid support mask, computed by `image_metrics`
as the existing foundation reports compute it, on the evaluation examples only. Paired by
seed: every arm sees identical examples, as Protocol 001's runs already did. SSIM is reported
for completeness and carries no acceptance role here.

**Margins and direction.** Superiority margin +0.30 dB for `M3 − M2`, one-sided lower bound
above zero. Noninferiority margin −0.20 dB for **`M3` against the best-performing other arm**,
that arm identified from the same run. Both margins are Protocol 002's, not new numbers; the
comparator for the second is named here because Protocol 002 states it in a setting with a
corruption axis, where "nominal quality" means the uncorrupted operating point against the
strongest eligible baseline. This fixture has no corruption axis, so that phrase has no
referent and one must be supplied. At n=400 the 0.099 dB half-width resolves +0.30 dB
comfortably, so naming the correct margin does not change the sample size.

It is supplied from the hypothesis rather than from convenience. The claim under test is that
modelling correlated observation error helps; a structured arm that loses to modelling no
uncertainty at all has not shown that, whatever it does against the diagonal control. The
comparator is written as *the best of the other arms* rather than as `none` so that it does
not hard-code an assumption about which arm wins — though on Protocol 001's evidence it
reduces to `none`, which leads at 43.708 dB against `diagonal` at 43.266 and `structured` at
38.223.

Selecting the comparator as a maximum makes it data-dependent, so the 95% coverage of the
noninferiority test is not exact: the larger of two estimates is biased upward. The direction
is the conservative one — an inflated comparator makes noninferiority harder to pass and so
errs against claiming success — and the stringent choice is kept deliberately. It is recorded
rather than corrected because a test that is harder than nominal cannot manufacture a
positive result, and any claim surviving it survives the exact test too.

**The live case this settles.** `M3` may improve over `M2` by more than 0.30 dB and remain
below `none`. Under a rule naming no comparator that outcome would pass on the superiority
test alone. Under this rule it does not: it fails noninferiority, and is to be reported as a
gain over the diagonal control that does not survive comparison with modelling no uncertainty
at all. Deciding this in advance is the point; after the run it would be a judgement call made
with the number in view.

**What a positive result establishes.** That the method can exploit correlated observation
error *when that error lies substantially inside its representable subspace*. Limitation 2
bounds this: it is necessary but not sufficient evidence for the hypothesis, and may not be
reported as sufficient.

**What a negative result establishes, stated in advance.** A loss or a null under this
configuration is materially stronger evidence against the mechanism than Protocol 001's
result was, precisely because of limitation 2: a method that cannot win where 97.2% of the
observation error lies in its own representable subspace is unlikely to win where less of it
does. If that is the outcome, it is to be reported as such and not re-litigated by appeal to
configuration — this protocol exists because the previous result was re-litigated that way,
and the same move must not be available twice. An unexplained divergence of the kind recorded
at Protocol 001 remains a possible outcome and would be reported as unexplained.

**Reporting.** All arms, all seeds, all outcomes including negative ones. If the achieved
half-width exceeds the margin being tested, report unresolved rather than adding samples.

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

## Amendment — 20 September 2026, before any run

Four omissions corrected while no result exists. None changes a frozen value, and none
responds to an outcome, because there is none. CONTRIBUTING.md permits amending a frozen
protocol with a reason and a date, and forbids revising acceptance rules from outcomes;
both hold here, since the run has not happened. After the run these would be revisions
rather than amendments, and the distinction is the whole point of writing them now.

1. **Added the decision rule.** The original text froze the configuration and the sample
   size but stated no hypothesis, named no metric, and fixed no acceptance margin — the half
   of a preregistration that does the work. Without it the result would have arrived and the
   question of what it means would have been answered with the number in view.
2. **Corrected the margin.** The sizing was justified by Protocol 002's −0.20 dB near-SOTA
   criterion, which governs a different comparison. The governing margin for structured
   against matched diagonal is Protocol 002's optional uncertainty hypothesis: +0.30 dB
   superiority with the 0.20 dB noninferiority condition alongside. `eval_samples=400` is
   unchanged and resolves both.
3. **Stated what a negative result establishes.** The original bounded a win and was silent
   on a loss, leaving exactly the asymmetry that allowed Protocol 001's result to be
   re-litigated.
4. **Made the criterion reproduce its own value.** As written it implied a continuum, over
   which `0.0004` is nearer the target. The criterion is applied over the enumerated sweep,
   and `0.0005` is retained because `0.0004` sits where the non-degeneracy clause's outcome
   depends on which noise-share definition is used.

## Second amendment — 20 September 2026, still before any run

One omission in the decision rule added above, found before it could matter.

**The noninferiority condition named no comparator.** It read "while nominal quality meets
the 0.20 dB noninferiority margin", carried over from Protocol 002, where "nominal" denotes
the uncorrupted operating point on a corruption axis this fixture does not have. In a
three-arm fixture the phrase has no referent, and the gap is decisive rather than pedantic:
`none` is the strongest arm on Protocol 001's evidence, so `M3` could clear +0.30 dB against
`M2` while remaining well below `none`, and under the unqualified rule that would have
passed. The comparator is now the best-performing other arm, chosen from the hypothesis —
modelling correlated error cannot be said to help if it loses to modelling none — and phrased
so it does not presuppose which arm leads.

Also recorded: Protocol 002's 0.30 dB was calibrated on a moderate-corruption aggregate and
is reused here on an uncorrupted fixture, a different evaluation object.

## Third amendment — 20 September 2026, still before any run

Two minor corrections, neither changing a value, a margin or a decision.

1. **Relocated stranded text.** The second amendment inserted the live-case paragraph ahead
   of three sentences about the earlier draft's sizing error without moving them, leaving a
   paragraph that opened on the M3-below-`none` case and closed on a citation correction —
   where "named the wrong quantity" could be misread as referring to the comparator decision.
   The surviving fact, that naming the correct margin does not change the sample size, moved
   up into "Margins and direction"; the retrospective is already recorded in the first
   amendment and is not repeated.
2. **Recorded the comparator's selection bias.** Choosing the best-performing other arm makes
   the comparator data-dependent, so nominal 95% coverage is not exact. The bias inflates the
   comparator and therefore makes the test harder, which is conservative for a success claim;
   it is kept and disclosed rather than adjusted.
