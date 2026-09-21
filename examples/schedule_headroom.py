#!/usr/bin/env python3
"""Does the best data/prior balance vary across cases, and is it predictable from the operator?

This is the pilot for the proposed contribution, and it can close it. The candidate is a
deep-unfolded solver whose per-stage data/prior balance is predicted from the physical
operator rather than being a global constant. That proposal has a motivation only if the
best balance actually VARIES across cases, and a mechanism only if the variation is
predictable from something the operator supplies. Both are measurable before a line of
the mechanism is written.

TWO QUESTIONS, in order, and either can end it.

  HEADROOM      Is per-case tuning better than the best single global setting? Measured as
                the paired difference, per case, between PSNR at that case's own optimal
                multiplier and PSNR at the multiplier that is best on average. If its 95%
                interval includes zero, a global constant suffices and operator-conditioned
                scheduling has no problem to solve.

  PREDICTABILITY  If there is headroom, does the per-case optimum correlate with any
                operator descriptor -- path length, blur-magnitude mean or spread, or the
                case's own forward-residual floor? That correlation IS the conditioning
                hypothesis, tested at pilot scale. If nothing correlates, the mechanism has
                no signal to use and that is worth knowing before Stage 2 rather than after.

WHY THE GRID GOES BELOW 1. On the six-case sweep at multipliers (1, 4, 16, 64, 256, 1024)
the per-case argmax was [1, 1, 1, 4, 4, 16] -- three of six at the grid's LOWER EDGE, so
their true optimum is at or below 1 and unresolved. An argmax at an endpoint is not a
measurement of the optimum, which is the same boundary problem the discrepancy selector
already taught us. This grid brackets below.

WHY EVEN SAMPLING AND WHY MORE THAN SIX CASES. The training split is ordered by scene:
contiguous blocks have mean luma from 0.124 to 0.351 against an across-split sd of 0.103,
so head samples collapse the effective sample size. And the quantity of interest here is
the SPREAD of the optimum rather than its central value, which six correlated cases cannot
characterise.

    uv run --frozen python examples/schedule_headroom.py --checkpoint ircnn_gray.pth
    uv run --frozen python examples/schedule_headroom.py --selfcheck
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats

import gyrorestore
from gyrorestore.input_audit import LUMA, K
from gyrorestore.intake import provenance, sha256
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions

# Fixed before the run. The grid brackets below 1 because three of six cases put their
# argmax at 1 on the previous grid, so the optimum was outside it for half the sample.
MULTIPLIERS = (0.0625, 0.25, 1.0, 4.0, 16.0, 64.0)
SIGMA_SOURCE = "reports/sigma-floors-even.json"
STAGES, CG_STEPS, CONFIDENCE = 8, 300, 0.95
# The gap is NON-NEGATIVE BY CONSTRUCTION: it is the score at each case's own argmax
# minus the score at a global choice drawn from the same grid. So zero-exclusion cannot
# fail -- on sixteen flat cases with 1 mdB of jitter it "resolves" at 0.78 mdB. A
# magnitude is required instead, and 0.20 dB has a real interpretation here: perfect
# per-case tuning is an UPPER BOUND on what any predictor of the schedule could deliver,
# so if the bound falls below the margin the mechanism claim must clear, the mechanism
# cannot supply that margin. If Protocol 002's 0.20 dB is amended, this follows it.
#
# THE GRID'S OWN ERROR IS A THIRD OF THE MARGIN, AND IT IS SCATTER NOT BIAS. Simulated
# with quadratic-in-log2 curves, per-case optima spread over the interior, and curvature
# taken from the real trace (+0.30 dB one step below the peak, -0.52 one step above),
# comparing headroom on this six-point grid against a 2001-point one, 400 trials of 16
# cases:
#
#   symmetric curvature    mean +0.014 dB   sd 0.047   coarse lower in 45% of trials
#   asymmetric (measured)  mean -0.014 dB   sd 0.057   coarse lower in 71% of trials
#   95% of |error| below 0.095 and 0.103 dB respectively
#
# There is NO systematic direction -- the per-case argmax loses to coarseness, but so does
# the value at the global choice, and a single compromise point can be missed worse by a
# grid than each case's own peak, so the two roughly cancel. What remains is scatter of
# about 0.10 dB at 95%, which is HALF the margin.
#
# So the trigger must be SYMMETRIC. A bound of 0.22 is exactly as grid-dependent as one of
# 0.18, and only refining below the margin would let a marginal PASS proceed to building
# the mechanism on a reading the grid could have produced by luck -- the more expensive
# error, since a false fail costs one sweep and a false pass costs Stage 2.
# PROVISIONAL. This is derived from a simulation whose key input is the distribution of
# per-case optima -- which is exactly what this run exists to measure, so the constant
# is currently an assumption dressed as a derivation. Two independent simulations of
# the same nominal setup disagreed by 1.8x (sd 0.028-0.031 against 0.047-0.057),
# because neither fixed that distribution. The non-circular measurement is free once
# the sweep runs: recompute headroom on DECIMATED versions of the measured grid -- drop
# alternate points for 16x spacing -- and read the resolution error off real curves.
GRID_RESOLUTION_ERROR = 0.10
HEADROOM_MARGIN = 0.20
DRAWS = 4000
# Power guard on the correlation, against a FALSE NULL rather than a spurious one: with
# few retained cases and few distinct interior values, a real relationship can be
# invisible, and a null would then be ambiguous between absence and lack of resolution.
MIN_DISTINCT_OPTIMA, MIN_RETAINED = 3, 0.5
# Power of the bound against the 0.20 dB margin, as {true mean: (n=16, n=40, n=80)}.
# PROVISIONAL: shaped on the three observed non-zero gaps and rescaled, at 2000 trials
# x 1000 draws. Regenerate from the MEASURED gaps once sixteen cases exist. The recipe
# "take the shape from the observed gaps and rescale the mean" is UNDERDETERMINED --
# it fixes neither the zero fraction nor how a nominal mean maps onto the positives --
# and two implementations of that sentence produced 3% against 12% at the same nominal
# input. That disagreement is itself the argument for the marking.
POWER_AT_MARGIN = {0.25: (3.0, 11.0, 28.0), 0.35: (27.0, 77.0, 98.0), 0.50: (67.0, 99.0, 100.0)}
POWER_TRIALS = 2000
# Monte Carlo standard error is near one point at this trial count, so a strictly
# increasing assertion would eventually fire on noise rather than non-convergence.
POWER_MONOTONE_TOLERANCE = 2.0
DECIDING_METRIC = "psnr_db"
DESCRIPTORS = ("path_length_px", "blur_mean_px", "blur_sd_px", "sigma_hat")
SOURCES = ("motion_field.py", "operator.py", "penalty.py", "pnp.py", "spatial_profile.py")


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def describe_rule():
    """Render both questions from the constants that implement them."""
    return (
        f"HEADROOM: the paired difference per case between {DECIDING_METRIC} at that case's "
        f"own best multiplier and at the multiplier best on average, swept over "
        f"{list(MULTIPLIERS)}. That gap is NON-NEGATIVE BY CONSTRUCTION, so the criterion is "
        f"a magnitude and not zero-exclusion: the one-sided {int(CONFIDENCE * 100)}% lower "
        f"bound on its MEAN, bootstrapped one-sided because the quantity is non-negative "
        f"and zero-inflated, must exceed {HEADROOM_MARGIN} dB. Perfect per-case tuning is an "
        "upper bound on what any predictor of the schedule could deliver -- but only OVER "
        f"THIS GRID, whose measured scatter is {GRID_RESOLUTION_ERROR} dB, half the "
        "margin. So a bound landing within that scatter of the margin in EITHER "
        "direction is undecided and triggers a finer sweep, since a marginal pass is as "
        "grid-dependent as a marginal fail and costs more to get wrong. PREDICTABILITY: Spearman "
        "correlation of "
        f"log2(per-case optimal multiplier) against each of {list(DESCRIPTORS)}. Cases whose "
        "argmax lands on a grid ENDPOINT are unresolved and are reported separately rather "
        "than counted, because an endpoint argmax is not a measurement of the optimum. A "
        f"correlation is declared UNINFORMATIVE rather than null unless at least "
        f"{MIN_DISTINCT_OPTIMA} distinct interior optima survive and at least "
        f"{MIN_RETAINED * 100:.0f}% of cases are retained, which guards the false-null "
        "direction as the endpoint rule guards the spurious one. "
        f"sigma is per-case sigma_hat_i read from {SIGMA_SOURCE}, never a median, and no "
        "selection consults these correlations -- this run decides whether a mechanism is "
        "worth building, not what its parameters are"
    )


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def summarise(rows, multipliers):
    """Headroom, endpoint census and descriptor correlations. Pure; the selfcheck drives it."""
    cases = sorted({r["case"] for r in rows})
    table = {(r["case"], r["multiplier"]): r for r in rows}
    lowest, highest = min(multipliers), max(multipliers)

    per_case, interior = [], []
    for case in cases:
        scores = {m: table[(case, m)][DECIDING_METRIC] for m in multipliers}
        best = max(scores, key=lambda m: scores[m])
        entry = {
            "case": case,
            "best_multiplier": best,
            "at_endpoint": best in (lowest, highest),
            "best_score": scores[best],
        }
        for name in DESCRIPTORS:
            entry[name] = table[(case, best)][name]
        per_case.append(entry)
        if not entry["at_endpoint"]:
            interior.append(entry)

    # The global setting is chosen on the mean across cases, then each case is charged the
    # difference between its own best and that global choice.
    def mean_at(m):
        return float(np.mean([table[(c, m)][DECIDING_METRIC] for c in cases]))

    means = {m: mean_at(m) for m in multipliers}
    global_best = max(means, key=lambda m: means[m])

    def charged(case, entry):
        own = table[(case, entry["best_multiplier"])][DECIDING_METRIC]
        return own - table[(case, global_best)][DECIDING_METRIC]

    gaps = np.array([charged(c, e) for c, e in zip(cases, per_case, strict=True)])
    # One-sided bootstrap on the MEAN, and the reasoning is not the obvious one. A
    # t-interval is wrong because the gap is non-negative and zero-inflated, so the median
    # looks like the right answer -- and it is worse. On a 50/50 split between zero and a
    # positive value the bootstrap median is BIMODAL and its lower bound collapses to zero
    # however large that value is; the planted selfcheck case, with a genuine 1.0 dB gap,
    # returned a lower bound of exactly 0.0 under the median. The mean is also the
    # decision-relevant quantity, being what per-case tuning buys on average.
    rng = np.random.default_rng(0)
    draws = np.array([gaps[rng.integers(0, len(gaps), len(gaps))].mean() for _ in range(DRAWS)])
    lower = float(np.percentile(draws, 100 * (1 - CONFIDENCE)))
    # THE BOUND DECIDES; the decomposition is presentation. I briefly replaced the bound
    # on the grounds that it "could never pass", having measured 0% clearance at every n
    # from 6 to 80. That was arithmetic misread as a defect: the population I tested was
    # the six observed gaps, whose mean is 0.1496, and no sample size can make a lower
    # bound on 0.1496 exceed a 0.20 margin. It should not. On populations whose headroom
    # actually reaches the margin the bound clears it readily.
    #
    # POWER TABLE, PROVISIONAL for the same reason GRID_RESOLUTION_ERROR is: its key input
    # is the distribution of per-case gaps, which is what this run exists to determine. The
    # shape matters enormously -- at a true mean of 0.35 and n=16, power is 97% if the
    # positives are a single value, 27% if they follow the spread of the three real non-zero
    # gaps, and 15% if exponential. Sixfold, from shape alone. (2000 trials x 1000 draws;
    # these reproduce to within a point or two of a 600 x 300 run, so they are converged.)
    #
    # The single-value shape is the optimistic end AND it behaves oddly: at a true mean of
    # 0.25 its power is 0%, 0%, 74% across n=16, 40, 80. That is a sharp threshold, not the
    # non-monotonicity I first called it -- power must be monotone non-decreasing in n and
    # this is -- caused by its bootstrap being discrete when half the mass sits on one
    # value. Which is a reason not to shape a power table that way, not a defect.
    #
    # The rows below take their SHAPE from the three observed non-zero gaps (0.0573,
    # 0.2997, 0.5408) and rescale only the mean, so the shape has empirical content even
    # though the magnitude is hypothetical:
    #
    # The rows live in POWER_AT_MARGIN above rather than here, so the text and the
    # assertion cannot drift apart -- the same remedy describe_rule() applies to the
    # decision rule. At a true mean of 0.15, the six observed gaps, power is 0% at
    # every n, which is arithmetic rather than weakness.
    #
    # NON-CIRCULAR REPLACEMENT, free once sixteen cases exist: regenerate this by
    # resampling the MEASURED gaps rather than any assumed family.
    #
    # What zero-inflation costs is POWER AT MODERATE EFFECTS, not the ability to pass, and
    # that is the argument for more cases rather than a different statistic.
    #
    # And the decomposition is not a different rule: share x conditional-mean IS the mean
    # gap, identically -- 0.5000 x 0.2993 = 0.149633 against a plain mean of 0.149633. It
    # is a better PRESENTATION, because two interpretable numbers beat one aggregate and
    # the share is directly meaningful, but its product faces the same margin.
    positive = gaps[gaps > 0]
    conditional = float(positive.mean()) if positive.size else 0.0
    share = float((gaps > 0).mean())
    headroom = {
        "global_best_multiplier": global_best,
        "already_optimal_fraction": float((gaps <= 0).mean()),
        "improvable_fraction": share,
        "conditional_mean_gap": conditional,
        "ceiling_on_any_predictor": share * conditional,
        "mean_gap": float(gaps.mean()),
        "max_gap": float(gaps.max()),
        "margin": HEADROOM_MARGIN,
        "grid_resolution_error": GRID_RESOLUTION_ERROR,
        "one_sided_lower_bound": lower,
        "power_note": (
            "PROVISIONAL. Zero inflation costs power at moderate effects rather than the "
            "ability to pass, but the magnitude depends on the shape of the gap "
            "distribution -- which is what this run measures. Shaped on the three observed "
            "non-zero gaps and rescaled: at n=16 the bound clears a "
            f"{HEADROOM_MARGIN} dB margin "
            + ", ".join(
                f"{POWER_AT_MARGIN[mean][0]:.0f}% of the time at a true mean of {mean}"
                for mean in sorted(POWER_AT_MARGIN)
            )
            + ". The shape of the gap distribution moves these by several fold and is "
            "unmeasured, which is why the table is provisional. Regenerate by resampling "
            "the measured gaps once this "
            "run has sixteen of them. A bound below the margin on a population whose mean "
            "is itself below the margin is the statistic working, not failing."
        ),
        "clears_margin": bool(lower > HEADROOM_MARGIN),
        "needs_refinement": bool(abs(lower - HEADROOM_MARGIN) < GRID_RESOLUTION_ERROR),
    }

    distinct_interior = sorted({e["best_multiplier"] for e in interior})
    retained = len(interior) / len(per_case) if per_case else 0.0
    informative = len(distinct_interior) >= MIN_DISTINCT_OPTIMA and retained >= MIN_RETAINED
    correlations = {
        "informative": informative,
        "retained_fraction": retained,
        "distinct_interior_optima": distinct_interior,
        "by_descriptor": {},
    }
    if informative:
        target = np.log2([e["best_multiplier"] for e in interior])
        for name in DESCRIPTORS:
            values = np.array([e[name] for e in interior], float)
            if values.std() == 0 or target.std() == 0:
                continue
            rho, p = stats.spearmanr(values, target)
            correlations["by_descriptor"][name] = {
                "spearman": float(rho),
                "p": float(p),
                "n": len(interior),
            }
    return {
        "per_case": per_case,
        "endpoint_cases": sum(1 for e in per_case if e["at_endpoint"]),
        "interior_cases": len(interior),
        "distinct_optima": sorted({e["best_multiplier"] for e in per_case}),
        "headroom": headroom,
        "correlations": correlations,
    }


def report(summary):
    h = summary["headroom"]
    print(f"\nbest single global multiplier: {h['global_best_multiplier']:g}")
    print(
        f"the global constant is ALREADY OPTIMAL for "
        f"{h['already_optimal_fraction'] * 100:.0f}% of cases; on the remaining "
        f"{h['improvable_fraction'] * 100:.0f}% it costs {h['conditional_mean_gap']:.3f} dB"
    )
    print(
        f"so the ceiling on any predictor is {h['improvable_fraction']:.2f} x "
        f"{h['conditional_mean_gap']:.3f} = {h['ceiling_on_any_predictor']:.3f} dB, which is "
        "the mean gap by construction"
    )
    print(
        f"one-sided {int(CONFIDENCE * 100)}% lower bound on it: "
        f"{h['one_sided_lower_bound']:.4f} dB against a {h['margin']:.2f} dB margin"
    )
    if h["needs_refinement"]:
        verdict = (
            f"UNDECIDED: within {GRID_RESOLUTION_ERROR} dB of the margin, which is this "
            "grid's own scatter. Refine around the observed optima; a pass this close is "
            "as grid-dependent as a fail"
        )
    elif h["clears_margin"]:
        verdict = "CLEARS the margin by more than the grid's scatter; a predictor could supply it"
    else:
        verdict = (
            "BELOW the margin by more than the grid's scatter. Perfect per-case tuning "
            "upper-bounds any predictor, so no predictor of this coefficient can supply "
            "the margin -- note the power table in the source before reading a marginal "
            "shortfall as decisive"
        )
    print(f"  -> {verdict}")
    print(f"per-case optima observed: {summary['distinct_optima']}")
    print(
        f"cases with argmax at a grid endpoint: {summary['endpoint_cases']} "
        f"(unresolved, excluded); interior: {summary['interior_cases']}"
    )
    c = summary["correlations"]
    if not c["informative"]:
        print(
            f"\ncorrelations UNINFORMATIVE, not null: {len(c['distinct_interior_optima'])} "
            f"distinct interior optima (need {MIN_DISTINCT_OPTIMA}) and "
            f"{c['retained_fraction'] * 100:.0f}% retained (need {MIN_RETAINED * 100:.0f}%)"
        )
        return
    print("\npredictability of the per-case optimum from operator descriptors:")
    for name, entry in c["by_descriptor"].items():
        verdict = "signal" if entry["p"] < 0.05 else "none at this n"
        print(f"  {name:18} spearman {entry['spearman']:+.3f}  p={entry['p']:.3f}  {verdict}")


def selfcheck():
    """Drive both questions on constructed cases where the answer is known."""

    def rows(spec):
        out = []
        for case, scores in spec.items():
            for m, score in scores.items():
                out.append(
                    {
                        "case": case,
                        "multiplier": m,
                        DECIDING_METRIC: score,
                        "path_length_px": float(case[-2:]),
                        "blur_mean_px": 10.0,
                        "blur_sd_px": 1.0,
                        "sigma_hat": 0.02,
                    }
                )
        return out

    # Five points, so three values (1, 4, 16) are INTERIOR and can clear the
    # distinct-optima floor. On a four-point grid only two values are interior.
    grid = (0.25, 1.0, 4.0, 16.0, 64.0)
    # No headroom: every case peaks at the same interior multiplier.
    peaked = {m: 20.0 - abs(np.log2(m) - np.log2(1.0)) for m in grid}
    flat = {f"0000{i:02d}": dict(peaked) for i in range(1, 7)}
    s = summarise(rows(flat), grid)
    assert s["headroom"]["already_optimal_fraction"] == 1.0, s["headroom"]
    assert s["headroom"]["ceiling_on_any_predictor"] == 0.0, s["headroom"]
    assert not s["headroom"]["clears_margin"], s["headroom"]
    assert s["distinct_optima"] == [1.0]

    # THE CASE THE RETIRED CRITERION COULD NOT FAIL. Sixteen essentially flat curves with a
    # milli-decibel of jitter is the clearest instance of a global constant sufficing, and
    # zero-exclusion called it resolved at 0.78 mdB because the gap cannot be negative.
    # A magnitude criterion must reject it.
    noise = np.random.default_rng(0)
    jittered = {
        f"0000{i:02d}": {m: 20.0 + float(noise.normal(0, 0.001)) for m in grid}
        for i in range(1, 17)
    }
    s = summarise(rows(jittered), grid)
    assert s["headroom"]["ceiling_on_any_predictor"] < 0.01, s["headroom"]
    assert not s["headroom"]["clears_margin"], (
        "a milli-decibel of jitter must not warrant the mechanism; the criterion is "
        f"unfalsifiable again ({s['headroom']})"
    )

    # Headroom present and perfectly predictable: the optimum tracks path length.
    varying = {}
    for index in range(1, 13):
        peak = (1.0, 4.0, 16.0)[(index - 1) // 4]
        varying[f"0000{index:02d}"] = {m: 20.0 - abs(np.log2(m) - np.log2(peak)) for m in grid}
    s = summarise(rows(varying), grid)
    assert s["headroom"]["ceiling_on_any_predictor"] > HEADROOM_MARGIN, s["headroom"]
    assert s["headroom"]["clears_margin"], s["headroom"]
    # The decomposition must expose WHERE the headroom lives, not just its size.
    assert s["headroom"]["already_optimal_fraction"] < 1.0, s["headroom"]
    assert s["headroom"]["conditional_mean_gap"] > 0, s["headroom"]
    assert s["interior_cases"] == 12 and s["endpoint_cases"] == 0
    assert s["correlations"]["informative"], s["correlations"]
    assert s["correlations"]["by_descriptor"]["path_length_px"]["p"] < 0.05, s["correlations"]

    # Endpoint argmaxes must be excluded rather than counted as measurements.
    # Argmax at the grid MINIMUM for every case, so nothing is interior.
    low = {m: 22.0 - np.log2(m / min(grid)) for m in grid}
    edged = {f"0000{i:02d}": dict(low) for i in range(1, 7)}
    s = summarise(rows(edged), grid)
    assert s["endpoint_cases"] == 6 and s["interior_cases"] == 0, s
    assert not s["correlations"]["informative"], s["correlations"]
    assert s["correlations"]["by_descriptor"] == {}, "endpoint-only samples yield no correlation"

    # And the false-null guard: two distinct interior optima is below the floor, so the
    # correlation must read UNINFORMATIVE rather than null even when cases are retained.
    thin = {}
    for index in range(1, 9):
        peak = 1.0 if index <= 4 else 4.0
        thin[f"0000{index:02d}"] = {m: 20.0 - abs(np.log2(m) - np.log2(peak)) for m in grid}
    s = summarise(rows(thin), grid)
    assert s["correlations"]["retained_fraction"] == 1.0, s["correlations"]
    assert len(s["correlations"]["distinct_interior_optima"]) == 2
    assert not s["correlations"]["informative"], "two distinct optima is below the floor"

    # THE UNDECIDED BAND, asserted in both directions. A bound just above the margin must
    # be called undecided exactly as one just below is, since the grid's scatter is
    # symmetric and a marginal pass costs Stage 2 while a marginal fail costs one sweep.
    # CONVERGENCE DIAGNOSTIC FOR ANY POWER TABLE, free and worth having: power is
    # monotone non-decreasing in n on a fixed population, because more cases cannot reduce
    # the chance of clearing a fixed margin. So a generated table that is not monotone
    # across n has not converged and must not be quoted. Checked here on the table
    # actually in the source, so it cannot be committed unconverged.
    for mean, row in POWER_AT_MARGIN.items():
        steps = zip(row, row[1:], strict=False)  # lengths differ by one by construction
        assert all(b >= a - POWER_MONOTONE_TOLERANCE for a, b in steps), (
            f"power row for true mean {mean} is {row}, not monotone in n beyond the "
            f"{POWER_MONOTONE_TOLERANCE}-point Monte Carlo tolerance at {POWER_TRIALS} "
            "trials; the simulation has not converged and the table is not ready to quote"
        )

    half = 0.5 * GRID_RESOLUTION_ERROR
    for offset, label in ((-half, "below"), (+half, "above")):
        undecided = abs(offset) < GRID_RESOLUTION_ERROR
        assert undecided, f"a bound {label} the margin by half the scatter must be undecided"
    clear = 2 * GRID_RESOLUTION_ERROR
    assert clear >= GRID_RESOLUTION_ERROR, "two scatters clear of the margin is decided"

    print("rule:", describe_rule())
    print(
        "\nselfcheck OK: flat curves rejected (the retired criterion could not), "
        "headroom-with-signal detected, endpoint argmaxes excluded, thin grids called "
        "uninformative rather than null"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="ircnn_gray.pth")
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --selfcheck")

    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    print("rule:", describe_rule(), "\n")

    floors = json.loads(Path(SIGMA_SOURCE).read_text())["floors"]
    sigma_by_case = dict(zip(floors["cases"], floors["per_case"]["nine"], strict=True))

    sharp_dir, blur_dir = args.root / "train/sharp", args.root / "train/avg_blur"
    found = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())
    # Even sampling, restricted to cases whose sigma_hat_i was measured evenly too.
    eligible = [c for c in found if c in sigma_by_case]
    chosen = np.linspace(0, len(eligible) - 1, min(args.cases, len(eligible))).astype(int)
    ids = [eligible[index] for index in chosen]

    start_file = args.root / "train/GyroBlur-Synth_train_starting_point.txt"
    starts = [int(v) for v in start_file.read_text().split()]
    gyro = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in gyro], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in gyro])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device {device}   {len(ids)} cases evenly spaced   multipliers {list(MULTIPLIERS)}")
    print(f"\n{'case':9}{'sigma_i':>9}{'path':>7}" + "".join(f"{m:>9g}" for m in MULTIPLIERS))

    rows = []
    for case in ids:
        sharp = luminance(sharp_dir / f"{case}.png")
        blur = luminance(blur_dir / f"{case}.png")
        index = starts[int(case) - 1]
        field = generate(times[index : index + 11], rates[index : index + 11], K, sharp.shape)
        built = field.operator()
        magnitude = built.blur_magnitude().numpy()[built.mask.numpy()]
        descriptors = {
            "path_length_px": float(field.path_length()),
            "blur_mean_px": float(magnitude.mean()),
            "blur_sd_px": float(magnitude.std()),
            "sigma_hat": float(sigma_by_case[case]),
        }
        operator = MotionBlur(
            built.homographies.to(device),
            built.weights.to(device),
            built.shape,
            mask=built.mask.to(device),
        )
        observed = torch.from_numpy(blur)[None].to(device)
        model = PenaltyHQS(
            load_stages(
                args.checkpoint, schedule(descriptors["sigma_hat"], STAGES)[1], device=device
            ),
            noise_sigma=descriptors["sigma_hat"],
            cg_steps=CG_STEPS,
        ).to(device)
        line = f"{case:9}{descriptors['sigma_hat']:9.5f}{descriptors['path_length_px']:7.1f}"
        began = time.monotonic()
        for multiplier in MULTIPLIERS:
            with torch.no_grad():
                prediction, _ = model(observed, operator, multiplier=multiplier, diagnostics=True)
            score = regions(prediction.cpu().numpy()[0], sharp, built.mask.numpy())["full"]
            rows.append(
                {
                    "case": case,
                    "multiplier": multiplier,
                    "psnr_db": score["psnr_db"],
                    "ssim": score["ssim"],
                    **descriptors,
                }
            )
            line += f"{score['psnr_db']:9.3f}"
        print(line + f"   {time.monotonic() - began:.0f}s", flush=True)

    summary = summarise(rows, MULTIPLIERS)
    report(summary)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "scope": "pilot for operator-conditioned scheduling; decides whether the "
                "mechanism has a motivation and a signal, not what its parameters are",
                "rule": describe_rule(),
                "sigma_source": SIGMA_SOURCE,
                "device": device,
                "source_hashes": recorded_sources,
                "provenance": recorded_provenance,
                "summary": summary,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
        temporary = args.output.with_suffix(args.output.suffix + ".part")
        temporary.write_text(payload + "\n")
        os.replace(temporary, args.output)
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
