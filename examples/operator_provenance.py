#!/usr/bin/env python3
"""What does the released motion field cost us, against the poses it encodes?

FORWARD-MODEL AUDIT, NOT PARAMETER SEARCH. No restoration is computed, no checkpoint is
loaded, no quality metric is consulted and nothing is selected. Protocol 008 forbids
parameter search on the test split; this measures a forward model against the observation
and can change no setting, so it is the same class of measurement as Protocol 010's input
audit.

WHAT THE TWO PATHS ACTUALLY ARE. This began as "our integration against their generator"
and that framing was wrong. `motion_field.generate()` does not reimplement anything: it
execs the vendor's own `generate_camera_motion_field.py` and intercepts
`compute_homography` to capture the exact 3x3 maps (motion_field.py:117-150). So

    H_gyro  the vendor generator's own homographies, captured exactly
    H_cmf   the RELEASED field decoded back into poses -- half resolution, eight
            quantised displacement increments, re-fit to nine projective maps by
            least squares (cmf_operator.decode)

Both derive from the same gyro trace through the same generator, and both re-origin at
index 4 of nine, so this is not sensor error, not an exposure-offset mismatch, and not a
reimplementation gap. It is the round-trip cost of the released representation.

WHY THAT IS WORTH MEASURING. Train ships no motion field and test ships one, so the
operator reaches the two splits by different routes. If the round trip is lossy, a method
that consumes the CMF at test time is handed a different operator from the one training
was tuned against, and the asymmetry is a confound in every test number rather than a
detail.

TWO CANDIDATE MECHANISMS WERE MEASURED AND ELIMINATED BEFORE THIS RULE WAS FIXED, and the
script records both so neither is re-litigated. (a) `decode` accepts a projective fit
whose reprojection error may reach `tolerance=0.001` normalised, about 0.64 px, which
would be a large pose error; measured, it comes in at 1.4e-6 to 1.9e-6, roughly 0.001 px,
so the released representation is projectively exact and the fit is not the mechanism.
(b) The gyro window could be misindexed, which would corrupt every training measurement
including sigma-hat; sweeping the starting index over -3..+3 on seven cases puts the
minimum at offset 0 in the plurality of cases with a shallow, smooth basin, and 1.5 px to
6.2 px of pose disagreement SURVIVES the best offset. So the window convention is right.

WHAT THE GAP IS NOT. It is tempting to read the released field as a LOSSY re-encoding of
the homographies that rendered the blur -- half resolution, eight quantised increments --
and so to read this gap as the cost of a round trip. The measurement refuses that. `decode`
fits nine global homographies to every point of the field and the worst reprojection error
over forty fields is 9.9e-07 normalised, about 0.0013 px, against a tolerance a thousand
times looser. A quantised or resolution-limited field could not be globally projective to
that precision. The encoding is EXACT; what it encodes is a different motion, not a
degraded one. Nothing here supports a fidelity claim against any method that consumes the
released field.

WHAT REMAINS. The two trajectories describe the same motion at a different magnitude and
axis mix: on case 000001 the captured path runs 64.0 px against the released field's
70.3 px, and the vendor generator's OWN encoded field differs from the released one by 5%
to 25% relative on the same windows. That narrows the origin to "NOT this script on these
windows" and no further. An earlier version of this paragraph read "so the difference is
in the gyro input, not in the code", which the measurement does not establish: a script
that reproduces neither is equally consistent with the authors having run DIFFERENT CODE
and with them having run the SAME CODE ON DIFFERENT INPUT. Both branches have a candidate
this repository already discloses -- the interpolation rule on the code side
(docs/physical-input-audit.md, Interpolation: the released generator interpolates linearly
while the paper describes cubic splines), and the index mapping or a per-case window on
the input side (same doc, Index-to-image).

WHAT THIS RUN EXCLUDED. Every global linear mechanism, bounded by the unrestricted 2x2
fit at R2 0.036 (see `global_linear_map`): a wrong exposure DURATION at 0.027, a per-axis
rate GAIN at 0.033, and an axis MIX. A wrong exposure CENTRE cancels analytically under
midpoint re-origining. A purely temporal error is excluded separately by the alignment,
which such an error requires to be near one in every case. The 4.9% timing discrepancy
the Timing row discloses -- windows spanning 47.56 ms against a nominal 50 ms, which the
vendor's 10/8 factor produces as its skip-rule correction -- is a global time scale and so
is the duration-scalar restriction, hence excluded by the same bound; that exclusion is
unconditional, where an argument from both operators sharing the convention would not be,
since they demonstrably do not share it. So no global calibration constant of any kind
accounts for this, and the mechanism is PER-CASE. An earlier version of this paragraph
named the exposure interval as the live hypothesis; this run refutes it.

    uv run --frozen python examples/operator_provenance.py --cases 40 --output runs/prov.json
    uv run --frozen python examples/operator_provenance.py --selfcheck
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats

import gyrorestore
from gyrorestore.cmf_operator import decode
from gyrorestore.input_audit import LUMA, K
from gyrorestore.intake import provenance, sha256
from gyrorestore.motion_field import generate

# Image centre and the four corners: where a rotation's disagreement is largest. The four
# corners sit at equal radius from the principal point, so an offset principal point shows
# up as a left/right or top/bottom imbalance among them and a scale error does not.
PROBES = np.array([[640, 360, 1], [0, 0, 1], [1279, 0, 1], [1279, 719, 1], [0, 719, 1]], float)
PROBE_NAMES = ("centre", "top_left", "top_right", "bottom_right", "bottom_left")
# Mean of the common-mode fraction under isotropy, simulated over 200k draws of five
# isotropic unit vectors: 0.4014, against an RMS of 0.4471 which is sqrt(5)/5. The mean is
# the right reference for a measured mean.
ISOTROPIC_MEAN = 0.4014
# Chance baseline for a mean |cos theta| between two unrelated directions in the plane.
# Without it a measured 0.67 reads as "mostly aligned" when it is in fact indistinguishable
# from no relationship at all.
RANDOM_ALIGNMENT = 2 / np.pi
# Share of cases a fixed but arbitrary per-case relative orientation puts above 0.9:
# 2.arccos(0.9)/pi. This, not an independent-direction-per-pose null, is what the competing
# hypotheses predict, and it is why a count of 9 in 40 is unremarkable.
ALIGNMENT_ABOVE_THRESHOLD_UNDER_NULL = 2 * np.arccos(0.9) / np.pi
# Our intrinsic against the two ways it could be wrong. The vendor script hardcodes the
# principal point of the UNCROPPED 1920x1080 frame; docs/physical-input-audit.md derives
# ours by subtracting the centre-crop origin (320, 180), and tests/test_motion_field.py:110
# tests that derivation. If the released field had instead been generated on the cropped
# grid with the uncropped principal point, VENDOR would fit it better on every case. If the
# frames were a 1.5x downscale rather than a crop, the focal lengths would divide too.
INTRINSICS = {
    "ours": np.array([[2139.03493, 0, 640], [0, 2133.82853, 360], [0, 0, 1]]),
    "uncropped_principal_point": np.array([[2139.03493, 0, 960], [0, 2133.82853, 540], [0, 0, 1]]),
    "downscaled_focal": np.array(
        [[2139.03493 / 1.5, 0, 640], [0, 2133.82853 / 1.5, 360], [0, 0, 1]]
    ),
}
CONFIDENCE = 0.95
# Fixed before the run: what counts as the two operators differing materially. A share of
# the exact path's own discrepancy, so it does not depend on the absolute level. The test
# is TWO-SIDED, because either direction is a real finding -- the released field fitting
# the observation worse is as consequential as it fitting better.
MATERIAL_SHARE = 0.10
SOURCES = ("motion_field.py", "cmf_operator.py", "operator.py", "input_audit.py")


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def describe_rule():
    """Render the reading from the constants, so text and behaviour cannot drift."""
    share = int(MATERIAL_SHARE * 100)
    return (
        "Paired per case on the test split: rms(H_cmf x_true - y) against "
        "rms(H_gyro x_true - y), both on the mask common to the two operators. The "
        "reading is the MEAN OF THE PER-CASE RATIOS (gyro - cmf) / gyro, two-sided, and "
        "the interval is on that mean. The ratio of the mean rms values is a different "
        "number and is reported separately as pooled_relative_reduction; it is not the "
        "reading. MATERIAL, in "
        f"whichever direction, when the {int(CONFIDENCE * 100)}% interval lies entirely "
        f"beyond {share}%: positive means the released field describes the blur better "
        "than the captured homographies, negative means the round trip through the field "
        "costs us. AGREEMENT is claimed only when that interval lies entirely INSIDE the "
        f"band of plus or minus {share}%, so a wide interval straddling zero reads as "
        "UNRESOLVED rather than as a null -- the same guard against a false null as "
        "against a spurious effect. Alongside it, the geometric disagreement between "
        "the two pose sets -- the largest displacement over the five probe points and "
        "the nine poses, in full-resolution pixels -- with its Spearman correlation "
        "against the reduction, and the ratio of the two path lengths. decode's own "
        "reprojection error is recorded as the evidence that the released "
        "representation is projectively exact, not as a candidate mechanism. Two further "
        "diagnostics discriminate the mechanism behind the gap without entering the "
        "reading: the per-probe displacements, kept rather than collapsed to their "
        "maximum, since the four corners sit at equal radius and so separate an offset "
        "principal point from a scale error; and the disagreement under two wrong "
        "intrinsics, which a genuinely mistaken intrinsic would win on nearly every case; "
        "and three readings of the SIGNED displacements -- the common-mode fraction, "
        "read against the MEAN isotropic reference of 0.401 rather than the 0.447 RMS, "
        "which distinguishes a pan/tilt differential from a roll-type one and nothing "
        "else; the alignment of the disagreement with the case's own motion, which "
        "was intended to separate a temporal error from an axis mix and does NOT, "
        "because every competing hypothesis makes the disagreement a fixed linear "
        "transform of the trajectory, under which an arbitrary per-case orientation "
        "already puts 28.7% of cases above 0.9; and the antisymmetry about the midpoint "
        "pose, which also separates nothing, since the re-origined trajectory is itself "
        "antisymmetric and duration-like, axis-mix-like and focal-like disagreements give "
        "an identical share. Both are retained with their nulls and marked "
        "non-discriminating against each other, though the alignment DOES exclude a "
        "purely temporal error, which predicts alignment near one in every case rather "
        "than an arbitrary angle. The test that separates the candidates is instead the "
        "restriction each places on a single GLOBAL linear map from a case's own motion "
        "to the disagreement: a wrong exposure duration is a scalar times the identity, a "
        "per-axis rate gain is diagonal, an axis mix is a fixed off-diagonal map, and the "
        "unrestricted 2x2 fit bounds all of them, so whatever it leaves unexplained is not "
        "a global calibration constant of any kind. "
        "No restoration, no checkpoint, no quality metric and no selection: "
        "this is a forward-model audit and can change no setting"
    )


def project(poses):
    """Track the probe points through every pose, in pixels."""
    points = np.einsum("kij,nj->kni", poses, PROBES)
    return points[..., :2] / points[..., 2:]


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def summarise(rows):
    """Paired reduction with an interval, plus the decode-error correlation. Pure."""
    if not rows:
        return {"cases": 0}
    relative = np.array([r["relative_reduction"] for r in rows])
    count = len(relative)
    half = (
        stats.t.ppf(0.5 + CONFIDENCE / 2, count - 1) * relative.std(ddof=1) / np.sqrt(count)
        if count > 1
        else None
    )
    low, high = (
        (float(relative.mean() - half), float(relative.mean() + half))
        if half is not None
        else (None, None)
    )
    summary = {
        "cases": count,
        "mean_gyro_rms": float(np.mean([r["gyro_rms"] for r in rows])),
        "mean_cmf_rms": float(np.mean([r["cmf_rms"] for r in rows])),
        # THE READING is the mean of per-case ratios, and the interval is on it. The
        # ratio of the mean rms values is also computable from the two fields below and
        # comes out different -- a mean of ratios is not a ratio of means -- so it is
        # carried here labelled rather than left for a reader to derive and mistrust.
        "mean_relative_reduction": float(relative.mean()),
        "pooled_relative_reduction": float(
            (np.mean([r["gyro_rms"] for r in rows]) - np.mean([r["cmf_rms"] for r in rows]))
            / np.mean([r["gyro_rms"] for r in rows])
        ),
        "ci": [low, high],
        "cmf_better_in": int((relative > 0).sum()),
        "material": low is not None and (low > MATERIAL_SHARE or high < -MATERIAL_SHARE),
        "excludes_zero": low is not None and (low > 0 or high < 0),
        "agrees": low is not None and low > -MATERIAL_SHARE and high < MATERIAL_SHARE,
        "max_decode_error_px": float(max(r["decode_error_px"] for r in rows)),
        "mean_pose_disagreement_px": float(np.mean([r["pose_disagreement_px"] for r in rows])),
        "mean_path_ratio": float(np.mean([r["path_ratio"] for r in rows])),
        # Which intrinsic fits the released field best, counted over cases. A genuinely
        # wrong intrinsic wins nearly every case; a scatter means none of them is the error.
        "intrinsic_best_counts": {
            name: sum(
                min(r["intrinsic_variants_px"], key=r["intrinsic_variants_px"].get) == name
                for r in rows
            )
            for name in rows[0]["intrinsic_variants_px"]
        },
        # Near one: a near-uniform image-plane shift, so a pan/tilt differential. Near
        # the isotropic reference or below: a roll-type error about the optical axis.
        "mean_common_mode_fraction": float(np.mean([r["common_mode_fraction"] for r in rows])),
        # sqrt(5)/5 is the RMS of the fraction under isotropy, NOT its mean, which
        # simulation over 200k draws of five isotropic unit vectors puts at 0.401 with
        # median 0.386. A measured MEAN must be read against the mean reference; the two
        # differ by 11% and a marginal case read against the wrong one would be misread.
        "isotropic_reference_mean": ISOTROPIC_MEAN,
        "isotropic_reference_rms": float(np.sqrt(5) / 5),
        # Pre-registered counts, so these read as a sign test rather than a threshold
        # chosen after seeing the distribution.
        "motion_alignment": {
            "mean": float(np.mean([r["motion_alignment"] for r in rows])),
            "above_0.9": sum(r["motion_alignment"] > 0.9 for r in rows),
            "chance_baseline": float(RANDOM_ALIGNMENT),
            # Null for the COUNT under a fixed per-case relative orientation, which is what
            # every competing hypothesis predicts. Simulated, 4000 draws of 40 cases.
            "count_null_mean": 11.4,
            "count_null_95": [6, 17],
            # Cannot separate the alternatives from each other, since each gives an
            # arbitrary fixed angle. It DOES exclude a purely temporal error, which
            # predicts alignment near one in every case: a duration error makes the
            # differential proportional to (t_k - t_mid).omega, parallel to omega by
            # construction, so cases far below the threshold are inconsistent with it.
            "count_separates_alternatives": False,
            "excludes_purely_temporal": True,
        },
        "antisymmetric_share": {
            "mean": float(np.mean([r["antisymmetric_share"] for r in rows])),
            "above_0.9": sum(r["antisymmetric_share"] > 0.9 for r in rows),
            # Duration-like, axis-mix-like and focal-like disagreements give an identical
            # share on the same trajectory, so this separates no hypothesis from another.
            "discriminates": False,
        },
        "global_linear_map": global_linear_map(rows),
        "mean_per_probe_px": {
            name: float(np.mean([r["per_probe_px"][name] for r in rows]))
            for name in rows[0]["per_probe_px"]
        },
    }
    disagreement = np.array([r["pose_disagreement_px"] for r in rows])
    ratio = np.array([r["path_ratio"] for r in rows])
    if count > 2 and disagreement.std() > 0:
        correlation = stats.spearmanr(disagreement, relative)
        summary["disagreement_vs_reduction"] = {
            "rho": float(correlation.statistic),
            "p": float(correlation.pvalue),
        }
        # A magnitude error is symmetric: the DEVIATION of the path ratio from one should
        # predict the gap while the signed ratio should not. Both are reported, because it
        # is the contrast between them that identifies the mechanism as a scale.
        for name, predictor in (
            ("abs_path_deviation", np.abs(ratio - 1.0)),
            ("signed_path_ratio", ratio),
        ):
            if predictor.std() > 0:
                link = stats.spearmanr(predictor, disagreement)
                summary[f"{name}_vs_disagreement"] = {
                    "rho": float(link.statistic),
                    "p": float(link.pvalue),
                }
        # How much disagreement survives where the magnitudes already agree: the part of
        # the gap that a scale correction could not remove. The filter conditions on equal
        # TOTAL PATH LENGTH, not on the absence of magnitude error of any kind -- path
        # length is a scalar summary of a nine-pose trajectory, so a case whose axes
        # disagree in compensating directions passes it. That is exactly the right
        # conditional for bounding an EXPOSURE-INTERVAL fit, which is itself a single
        # scalar on path length, and it makes the ceiling tighter than a general
        # magnitude-residual reading would. path_ratio is computed deterministically from
        # the two pose sets, so this selection carries no sampling noise and regression to
        # the mean does not apply to the floor it reports.
        settled = np.abs(ratio - 1.0) < 0.03
        if settled.any():
            summary["disagreement_at_unit_ratio"] = {
                "cases": int(settled.sum()),
                "median_px": float(np.median(disagreement[settled])),
                "median_px_elsewhere": float(np.median(disagreement[~settled]))
                if (~settled).any()
                else None,
            }
    return summary


def global_linear_map(rows):
    """Best GLOBAL linear map from own motion to disagreement, and its restrictions.

    Solved from the per-case normal equations, so it needs no stored vectors. Each
    candidate mechanism is a restriction of the same 2x2 map, so their explained variance
    is directly comparable, and the unrestricted fit bounds all of them: whatever it
    leaves unexplained is not a global function of the trajectory and therefore not a
    calibration constant of any kind.
    """
    xtx = sum(np.array(r["motion_map_normal"]["xtx"]) for r in rows)
    xty = sum(np.array(r["motion_map_normal"]["xty"]) for r in rows)
    yty = sum(np.array(r["motion_map_normal"]["yty"]) for r in rows)
    ysum = sum(np.array(r["motion_map_normal"]["ysum"]) for r in rows)
    count = sum(r["motion_map_normal"]["n"] for r in rows)
    # Total variance of the disagreement about its own mean, from the accumulators alone.
    total = float(np.trace(yty) - (ysum @ ysum) / count)

    def explained(candidate):
        """Residual sum of squares for y = X.M, expanded so no vector is needed."""
        residual = float(
            np.trace(yty)
            - 2 * np.trace(candidate.T @ xty)
            + np.trace(candidate.T @ xtx @ candidate)
        )
        return 1 - residual / total if total > 0 else 0.0

    unrestricted = np.linalg.solve(xtx, xty)
    diagonal = np.diag([xty[j, j] / xtx[j, j] for j in (0, 1)])
    scalar = np.eye(2) * (np.trace(xty) / np.trace(xtx))
    return {
        # A single scalar: the signature of a wrong exposure DURATION.
        "duration_scalar_r2": explained(scalar),
        # Diagonal: the signature of a PER-AXIS GAIN error on the angular rates.
        "per_axis_gain_r2": explained(diagonal),
        # Unrestricted: an upper bound on EVERY global linear mechanism, axis mix included.
        "any_global_linear_r2": explained(unrestricted),
        "unrestricted_map": unrestricted.tolist(),
        "implied_per_axis_gains": np.diag(diagonal).tolist(),
        # Set when even the unrestricted map explains almost nothing, which excludes the
        # whole family of global calibration constants and leaves a per-case mechanism.
        "excludes_global_calibration": bool(explained(unrestricted) < 0.10),
    }


def verdict(summary):
    if summary["material"]:
        direction = (
            "the released field describes the blur BETTER than the captured homographies"
            if summary["mean_relative_reduction"] > 0
            else "the round trip through the released field COSTS us; test-time operators "
            "built from the CMF are worse than the ones train was tuned against"
        )
        return "MATERIAL: " + direction
    if summary["agrees"]:
        return "the two operators AGREE to within the material band"
    if summary["excludes_zero"]:
        # A real gap, of a size the run cannot call material either way. Reporting this as
        # a plain null would discard an established effect; reporting it as material would
        # claim a threshold the interval does not clear.
        worse = summary["mean_relative_reduction"] < 0
        side = "the released field fits WORSE" if worse else "the released field fits BETTER"
        return (
            f"REAL BUT UNSIZED: {side} than the captured homographies -- the interval "
            "excludes zero, so the gap is established, but it straddles the material "
            "threshold, so whether it matters at that threshold is undecided"
        )
    return "UNRESOLVED: the interval is too wide to separate agreement from a real gap"


def selfcheck():
    """Drive the reading on constructed rows where the answer is known."""

    def rows(values, disagreement=None):
        disagreement = disagreement or [3.0] * len(values)
        return [
            {
                "gyro_rms": 0.02,
                "cmf_rms": 0.02 * (1 - v),
                "relative_reduction": v,
                "decode_error_px": 0.001,
                "pose_disagreement_px": d,
                "per_probe_px": dict.fromkeys(PROBE_NAMES, d),
                "per_probe_vector_px": dict.fromkeys(PROBE_NAMES, [d, 0.0]),
                "common_mode_fraction": 1.0,
                "motion_map_normal": {
                    "xtx": [[100.0, 0.0], [0.0, 100.0]],
                    "xty": [[20.0, 0.0], [0.0, 50.0]],
                    "yty": [[4.0, 0.0], [0.0, 25.0]],
                    "ysum": [0.0, 0.0],
                    "n": 45,
                },
                "motion_alignment": 0.95,
                "antisymmetric_share": 0.95,
                "intrinsic_variants_px": {"ours": d, "uncropped_principal_point": d + 1},
                "path_ratio": 1.0 + v,
            }
            for v, d in zip(values, disagreement, strict=True)
        ]

    tight = summarise(rows([0.002, -0.001, 0.003, 0.000, -0.002, 0.001]))
    assert tight["agrees"] and not tight["material"], tight
    assert "AGREE" in verdict(tight)

    better = summarise(rows([0.31, 0.28, 0.35, 0.29, 0.33, 0.30]))
    assert better["material"] and not better["agrees"] and better["cmf_better_in"] == 6
    assert "BETTER" in verdict(better)

    # The reversed sign is a finding in its own right, not a magnitude to be folded in.
    worse = summarise(rows([-0.31, -0.28, -0.35, -0.29, -0.33, -0.30]))
    assert worse["material"] and not worse["agrees"] and worse["cmf_better_in"] == 0
    assert "COSTS" in verdict(worse)

    # A wide interval containing zero must NOT read as agreement: that is the false null
    # the two-sided band exists to catch, and the first draft of this script got it wrong.
    wide = summarise(rows([0.40, -0.45, 0.38, -0.42, 0.05, -0.30]))
    assert not wide["agrees"] and not wide["material"] and not wide["excludes_zero"], wide
    assert "UNRESOLVED" in verdict(wide)

    # A gap that clears zero but straddles the threshold is neither null nor material, and
    # this is the case the real run landed in, so it must read as its own outcome.
    unsized = summarise(rows([-0.14, -0.09, -0.16, -0.07, -0.12, -0.11]))
    assert unsized["excludes_zero"] and not unsized["material"] and not unsized["agrees"]
    assert "REAL BUT UNSIZED" in verdict(unsized) and "WORSE" in verdict(unsized)

    # A real but immaterial difference is neither agreement nor a finding.
    small = summarise(rows([0.04, 0.05, 0.03, 0.045, 0.035, 0.04]))
    assert small["agrees"] and not small["material"], small

    # The disagreement correlation has to track a planted relationship.
    planted = summarise(
        rows([-0.05, -0.12, -0.20, -0.31, -0.44, -0.60], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    )
    assert planted["disagreement_vs_reduction"]["rho"] == -1.0, planted
    # The constructed rows put path_ratio at 1 + v, so a signed-ratio predictor tracks the
    # reduction perfectly while the absolute deviation does not: the reverse of a scale
    # mechanism, which is what makes the contrast between the two a real discriminator.
    assert planted["signed_path_ratio_vs_disagreement"]["rho"] == -1.0, planted
    assert planted["intrinsic_best_counts"]["ours"] == 6, planted
    assert planted["mean_common_mode_fraction"] == 1.0, planted
    assert abs(planted["isotropic_reference_rms"] - 0.4472) < 1e-3, planted
    assert abs(planted["isotropic_reference_mean"] - 0.4014) < 1e-3, planted
    assert planted["motion_alignment"]["above_0.9"] == 6, planted
    assert abs(planted["motion_alignment"]["chance_baseline"] - 0.6366) < 1e-3, planted
    assert not planted["motion_alignment"]["count_separates_alternatives"], planted
    assert planted["motion_alignment"]["excludes_purely_temporal"], planted
    assert not planted["antisymmetric_share"]["discriminates"], planted
    # The planted accumulators encode y = diag(0.2, 0.5).x exactly, so the diagonal
    # restriction must explain all of it while a single scalar must not -- which is the
    # contrast that separates a per-axis gain from a duration error.
    fit = planted["global_linear_map"]
    assert abs(fit["per_axis_gain_r2"] - 1.0) < 1e-9, fit
    assert abs(fit["any_global_linear_r2"] - 1.0) < 1e-9, fit
    assert fit["duration_scalar_r2"] < 0.95, fit
    assert fit["implied_per_axis_gains"] == [0.2, 0.5], fit
    assert not fit["excludes_global_calibration"], fit
    assert abs(ALIGNMENT_ABOVE_THRESHOLD_UNDER_NULL - 0.2871) < 1e-3
    assert planted["antisymmetric_share"]["above_0.9"] == 6, planted

    # A single case cannot produce an interval, and must not emit infinity into the JSON.
    lone = summarise(rows([-0.30]))
    assert lone["ci"] == [None, None] and not lone["material"] and not lone["agrees"]
    assert "UNRESOLVED" in verdict(lone)
    json.dumps(lone, allow_nan=False)

    print("rule:", describe_rule())
    print(
        "\nselfcheck OK: agreement, both material directions, a wide interval read as "
        "unresolved rather than null, an immaterial difference, a lone case that stays "
        "JSON-serialisable, and the planted disagreement correlation all read distinctly"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return

    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    print("rule:", describe_rule(), "\n")

    split = args.root / "test"
    ids = sorted(p.stem for p in (split / "camera_motion_field").glob("*.npy"))
    chosen = np.linspace(0, len(ids) - 1, min(args.cases, len(ids))).astype(int)
    ids = [ids[index] for index in chosen]
    starts = [
        int(v) for v in (split / "GyroBlur-Synth_test_starting_point.txt").read_text().split()
    ]
    gyro = [line.split() for line in (args.root / "gyro_test.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in gyro], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in gyro])

    print(f"{len(ids)} test cases evenly spaced")
    header = (
        f"{'case':9}{'gyro rms':>10}{'cmf rms':>10}{'reduction':>11}"
        f"{'disagree':>10}{'path rel':>10}{'fit px':>9}"
    )
    print(header)
    rows, failures = [], []
    for case in ids:
        sharp = luminance(split / f"sharp/{case}.png")
        observed = luminance(split / f"avg_blur/{case}.png")
        try:
            vectors = np.load(split / f"camera_motion_field/{case}.npy", allow_pickle=False)
            cmf_field, fit_errors = decode(vectors)
            index = starts[int(case) - 1]
            gyro_field = generate(
                times[index : index + 11], rates[index : index + 11], K, sharp.shape
            )
            gyro_op, cmf_op = gyro_field.operator(), cmf_field.operator()
        except (ValueError, IndexError) as error:
            failures.append({"case": case, "error": str(error)})
            print(f"{case:9}  skipped: {error}", flush=True)
            continue

        common = gyro_op.mask.numpy() & cmf_op.mask.numpy()
        with torch.no_grad():
            reference = torch.from_numpy(sharp)[None]
            gyro_pred = gyro_op.forward(reference).numpy()[0]
            cmf_pred = cmf_op.forward(reference).numpy()[0]
        gyro_rms = float(np.sqrt(np.mean(((gyro_pred - observed)[common]) ** 2)))
        cmf_rms = float(np.sqrt(np.mean(((cmf_pred - observed)[common]) ** 2)))
        # decode fits in normalised coordinates where one unit spans the field width, and
        # the field is half resolution, so a normalised error is (W/2) full-res pixels.
        fit_px = max(fit_errors) * vectors.shape[1]
        target = project(cmf_field.point_homographies)
        # SIGNED two-component displacements, (poses, probes, 2). The norm is taken only
        # where a magnitude is wanted: direction is what separates the two candidates for
        # the residual, and a norm discards it.
        offsets = project(gyro_field.point_homographies) - target
        magnitude = np.linalg.norm(offsets, axis=2)
        disagreement = float(np.abs(offsets).max())
        # Keep the per-probe displacements rather than only their maximum: collapsing them
        # discards the spatial structure that separates a geometric offset from a scale.
        per_probe = dict(zip(PROBE_NAMES, np.abs(offsets).max(axis=(0, 2)).tolist(), strict=True))
        # COMMON-MODE FRACTION, per pose across the probes and then averaged over poses
        # weighted by that pose's displacement, since the midpoint pose is the shared
        # origin and carries no displacement to measure a direction from. One means every
        # probe moves the same way.
        #
        # THIS DOES NOT SEPARATE A TIMING OFFSET FROM AN AXIS MIX, and an earlier note
        # here claimed it did. Any small differential rotation about a pan or tilt axis
        # gives a near-uniform displacement field, so an axis mix produces high common
        # mode too for ordinary handshake. What this measures is whether the differential
        # rotation is PAN/TILT or ROLL: a roll-type error rotates the field about the
        # optical axis and would land near the isotropic reference or below. So a high
        # value rules out roll and separates nothing else.
        weight = magnitude.sum(axis=1)
        aligned = np.linalg.norm(offsets.sum(axis=1), axis=1)
        common_mode = (
            float(
                (aligned[weight > 0] / weight[weight > 0] * weight[weight > 0]).sum() / weight.sum()
            )
            if weight.sum() > 0
            else 0.0
        )
        # MOTION ALIGNMENT separates a TEMPORAL error from an axis mix. A wrong exposure
        # duration or centre makes the differential rotation proportional to omega, hence
        # parallel or antiparallel to the case's own displacement; an axis mix reconstructs
        # P.omega, so its differential (P - I).omega is not parallel to omega. Weighted
        # mean of |cos theta| between the common-mode disagreement and the case's own
        # motion, per pose.
        #
        # MEASURED, THIS DISCRIMINATES NOTHING, and the reason is worth keeping because it
        # is not the naive baseline. Under the competing hypotheses the disagreement is a
        # FIXED linear transform of the trajectory -- an axis mix is (P - I).omega, a focal
        # error is a scale -- so the relative orientation is constant across the poses of a
        # case and the weighted mean collapses to |cos| of one arbitrary angle. With that
        # angle uniform, the mean is 2/pi and the share above 0.9 is 2.arccos(0.9)/pi =
        # 0.287, so 40 cases give an expected 11.4 above threshold with a 95% interval of
        # [6, 17]. The measured 9 sits INSIDE that interval. The naive null -- an
        # independent direction per pose -- would put the expected count near 1 and make 9
        # look like a strong minority signal, but it does not describe any hypothesis on the
        # table. Path curvature is not the excuse either: chord-to-arc runs 0.915 to 0.999
        # and the mean-to-edge angular velocity angle 9 to 26 degrees, capping curvature
        # loss at |cos| of about 0.90.
        own_motion = (project(gyro_field.point_homographies) - PROBES[:, :2]).mean(axis=1)
        common_vector = offsets.mean(axis=1)
        scale = np.linalg.norm(common_vector, axis=1) * np.linalg.norm(own_motion, axis=1)
        usable = scale > 1e-9
        alignment = (
            float(
                np.abs((common_vector * own_motion).sum(axis=1))[usable].sum() / scale[usable].sum()
            )
            if usable.any()
            else 0.0
        )
        # ANTISYMMETRY IS NOT SPECIFIC TO ANY MECHANISM, and an earlier comment here said
        # a share near one was a duration error. It is not. The re-origined trajectory is
        # itself antisymmetric about the midpoint, so any disagreement proportional to the
        # trajectory inherits that: simulated on this exact statistic, a duration-like, an
        # axis-mix-like and a focal-like disagreement give an IDENTICAL share on the same
        # trajectory. So a measured 0.908 says the disagreement scales with the trajectory,
        # which was never in doubt, and it is kept only as a check that no large constant
        # component is present.
        #
        # THE ANALYTIC POINT SURVIVES AND IS WHAT MATTERS. Both pose sets are re-origined at
        # the midpoint -- motion_field.py:19 gives nine midpoint-to-time homographies and
        # cmf_operator.py:29 subtracts offsets[:, 4:5] -- so a pure exposure-CENTRE shift
        # cancels to first order: both are the rotation from the midpoint and a constant
        # offset drops out. The forward residual is built from these same poses, so the
        # centre is UNIDENTIFIABLE THERE TOO, not merely in this audit. A per-case
        # two-parameter exposure fit would therefore fit better than one parameter while
        # the centre estimate was noise. Duration is the identifiable parameter; a centre
        # offset, if fitted at all, belongs as a single global scalar with a pre-registered
        # check that it is distinguishable from zero.
        arm = np.arange(1, 5)
        antisymmetric = ((common_vector[4 + arm] - common_vector[4 - arm]) / 2) ** 2
        symmetric = ((common_vector[4 + arm] + common_vector[4 - arm]) / 2) ** 2
        total = antisymmetric.sum() + symmetric.sum()
        antisymmetric_share = float(antisymmetric.sum() / total) if total > 0 else 0.0
        # NORMAL EQUATIONS for a GLOBAL linear map from the case's own motion to the
        # disagreement, accumulated per case so the fit can be solved once over all cases
        # without storing every vector. This is the test that actually separates the
        # candidates, because each predicts a different RESTRICTION on that 2x2 map:
        # a wrong exposure duration is a single scalar times the identity, since it scales
        # the whole trajectory; a per-axis gain error on the angular rates is DIAGONAL,
        # because rotation about x moves the image vertically and about y horizontally, so
        # independent rate gains scale the two image axes independently; and an axis mix is
        # a fixed off-diagonal map. Anything not explained by the unrestricted 2x2 is not a
        # global function of the trajectory at all, and so is not a calibration constant.
        own_flat = (project(gyro_field.point_homographies) - PROBES[:, :2]).reshape(-1, 2)
        dis_flat = offsets.reshape(-1, 2)
        motion_map_normal = {
            "xtx": (own_flat.T @ own_flat).tolist(),
            "xty": (own_flat.T @ dis_flat).tolist(),
            "yty": (dis_flat.T @ dis_flat).tolist(),
            "ysum": dis_flat.sum(axis=0).tolist(),
            "n": int(len(dis_flat)),
        }
        # The single most-displaced pose, whose per-probe vectors are the pattern itself.
        extremal = int(magnitude.mean(axis=1).argmax())
        per_probe_vector = {
            name: offsets[extremal, i].tolist() for i, name in enumerate(PROBE_NAMES)
        }
        path_ratio = cmf_field.path_length() / gyro_field.path_length()
        # Does a different intrinsic fit the released field better than ours?
        variants = {}
        for name, candidate in INTRINSICS.items():
            variant = generate(
                times[index : index + 11], rates[index : index + 11], candidate, sharp.shape
            )
            variants[name] = float(np.abs(project(variant.point_homographies) - target).max())
        rows.append(
            {
                "case": case,
                "gyro_rms": gyro_rms,
                "cmf_rms": cmf_rms,
                "relative_reduction": (gyro_rms - cmf_rms) / gyro_rms,
                "decode_error_px": fit_px,
                "pose_disagreement_px": disagreement,
                "per_probe_px": per_probe,
                "per_probe_vector_px": per_probe_vector,
                "common_mode_fraction": common_mode,
                "motion_alignment": alignment,
                "antisymmetric_share": antisymmetric_share,
                "motion_map_normal": motion_map_normal,
                "intrinsic_variants_px": variants,
                "path_ratio": path_ratio,
                "common_mask_fraction": float(common.mean()),
            }
        )
        print(
            f"{case:9}{gyro_rms:10.5f}{cmf_rms:10.5f}"
            f"{(gyro_rms - cmf_rms) / gyro_rms * 100:10.2f}%"
            f"{disagreement:10.2f}{path_ratio:10.3f}{fit_px:9.4f}",
            flush=True,
        )
        # Persist after EVERY case. The scheduling pilot crashed ten cases in and wrote
        # nothing, discarding twenty minutes; only a captured log saved the rows.
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(
                {
                    "scope": "forward-model audit on the test split; no restoration, no "
                    "checkpoint, no quality metric, nothing selected",
                    "rule": describe_rule(),
                    "source_hashes": recorded_sources,
                    "provenance": recorded_provenance,
                    "complete": False,
                    "summary": summarise(rows),
                    "failures": failures,
                    "rows": rows,
                },
                indent=2,
                allow_nan=False,
            )
            temporary = args.output.with_suffix(args.output.suffix + ".part")
            temporary.write_text(payload + "\n")
            os.replace(temporary, args.output)

    summary = summarise(rows)
    print(
        f"\n{summary['cases']} cases: gyro rms {summary['mean_gyro_rms']:.5f}, "
        f"cmf rms {summary['mean_cmf_rms']:.5f}"
    )
    interval = (
        f"[{summary['ci'][0] * 100:+.2f}%,{summary['ci'][1] * 100:+.2f}%]"
        if summary["ci"][0] is not None
        else "[no interval from one case]"
    )
    print(
        f"relative reduction {summary['mean_relative_reduction'] * 100:+.2f}% "
        f"{interval}, cmf better in {summary['cmf_better_in']}/{summary['cases']}"
    )
    print(
        f"pose disagreement {summary['mean_pose_disagreement_px']:.2f} px mean, "
        f"path length ratio {summary['mean_path_ratio']:.3f} mean, "
        f"decode fit error at most {summary['max_decode_error_px']:.4f} px"
    )
    if "disagreement_vs_reduction" in summary:
        link = summary["disagreement_vs_reduction"]
        print(f"disagreement vs reduction: rho {link['rho']:+.3f}, p {link['p']:.4f}")
    reversal = summary["cmf_better_in"] / summary["cases"]
    print(
        f"  the aggregate is not uniform: the released field wins in "
        f"{summary['cmf_better_in']}/{summary['cases']} cases, {reversal * 100:.1f}%"
    )
    print(
        f"  pooled (ratio of mean rms) {summary['pooled_relative_reduction'] * 100:+.2f}%, "
        "reported for comparison and not the reading"
    )
    print("  ->", verdict(summary))
    if failures:
        print(f"  {len(failures)} cases skipped")
    if args.output:
        payload = json.loads(args.output.read_text())
        payload["complete"], payload["summary"] = True, summary
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
