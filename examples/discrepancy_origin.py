#!/usr/bin/env python3
"""Is the forward-model discrepancy geometric or radiometric?

*** THIS PROBE IS NOT VALID ON THIS DATASET. DO NOT READ ITS VERDICT. ***

FLAT rests on "geometric error is zero on a uniform patch", which requires the patch to
be uniform over the distance the warp MOVES it. The flat set is selected from
`baselines.gradient`, a one-pixel forward difference, so it means "no adjacent-pixel
variation" -- a different and much weaker condition. Measured on pure geometry with no
radiometric content at all, FLAT rises monotonically with displacement:

    shift px      1      2      4      8     16     24     64
    FLAT      0.114  0.167  0.231  0.332  0.471  0.584  0.530*
    (*on a larger test image; the smaller one saturates)

This dataset's motion is 43 to 82 px (MotionField.path_length on the first six training
cases). So the probe is calibrated at one pixel and used at fifty to eighty, and the
leakage inflates flat_rms, pushing the verdict toward RADIOMETRIC -- the reading that
would kill the calibration direction, on an artefact of the gradient footprint. Its run
on twelve training cases returned FLAT 0.508, which is exactly what pure geometry
produces at that displacement. That run supports no conclusion.

A SECOND, INDEPENDENT DEFECT: the stencil is one-sided. `baselines.gradient` is a
FORWARD difference, x[i+1] - x[i], blind to x[i-1]. So the pixel immediately AFTER an
edge has gradient exactly zero and takes the full residual under a shift:

    x         [0. 0. 0. 1. 1. 1.]
    |grad|    [0. 0. 1. 0. 0. 0.]
    residual  [ 1.  0.  0. -1.  0.  0.]
    zero-gradient set includes index 3, whose residual is -1

That fails at ONE pixel, not only at blur scale. On synthetic fields with finite flat
blocks -- so that a shift can carry an edge into a patch interior, which is what a real
blur does -- the zero-gradient set carries the ENTIRE geometric residual: its rms equals
the global rms to within 1% at every displacement from 1 to 48 px. On the real data,
100% of zero-gradient pixels have structure within 30 px while the blur integrates over
43-72 px, and 80.5-93.7% have structure within FIVE pixels (cases 000001-000003, distance to the
nearest nonzero-gradient pixel, measured on the geometric validity mask). The set is 16% of the
valid area
and none of it is out of geometry's reach; the count was never the issue.

A strict-flat decomposition built on that set has been REMOVED rather than corrected. It
reported a systematic signed bias, 12 of 12 cases positive, and attributed it to
radiometry. It was measuring the signed geometric residual of edges dragged across
nominally-flat pixels -- precisely the confound that made SIGNED useless globally, not an
escape from it.

Selecting the flat set at motion scale instead -- local standard deviation over a window
of order the displacement, via separable box filters -- improves it without clearly
rescuing it. Two measured points on one synthetic image: at 2x the displacement,
pure-geometric FLAT is 0.292 against a 0.30 threshold, which reads geometry correctly but
with 0.008 of margin; at 4x it goes to zero and no pixels survive at 64 px. Two points
cannot support "no window works", and the 2x surviving-pixel count on real scenes is the
number that would settle it and was not measured. The claim here is only that the margin
at 2x is too thin to rely on and that the empirical null below is a better instrument
regardless.

WHAT SURVIVES, independent of the gradient footprint, AND ONLY FOR THE TRAINING SPLIT:
CLIP measured 0.00 with 0.00% of pixels at the rail across all twelve cases. That is
correct here and it is narrower than it sounds.

The dataset ships a `sat_mask` per case, nonzero over 0.2-3.5% of the frame, which looks
at first like evidence that saturation is present and CLIP is blind to it. It is not a
record of clipping that occurred: the vendor's training pipeline ADDS it,
`_vendor/gyrodeblurnet/train.py:198` being `blur += alpha * sat_mask` followed by a clip.
Its values top out at 38-83 of 255, so nothing in it is near a rail either.

And the vendor README states the asymmetry plainly: for the TEST split "saturations have
already been added to the blurred images", for train they have not. Measured over forty
cases evenly spaced across each split -- not the first forty:

    train   mean luma 0.266 [0.091, 0.535]   cases with any pixel >= 0.99:  1/40
    test    mean luma 0.228 [0.070, 0.578]   cases with any pixel >= 0.99: 11/40

One in forty against eleven in forty. The asymmetry is real. The training blurs this probe
measured contain essentially no saturation, so the finding is sound for them.

THE REAL CONSEQUENCE IS A TRAIN/TEST FORWARD-MODEL MISMATCH, not a defect in CLIP. Test
blurs contain synthesised saturation that a purely linear operator cannot represent;
training blurs do not. Every measurement in this project is on train. The benchmark is on
test. Protocol 002 requires a "geometric/saturation/reference mask" common to every
method, and the mask in use is the geometric one only -- harmless on train where nothing
is saturated, not harmless on test.

RETRACTED, and it was mine: an earlier version of this note claimed the splits differ
four-fold in mean luma, 0.33 against 0.08. That was the first six IDs of each split, and
the test split's first six happen to be dark. Across forty evenly spaced cases the means
are 0.266 and 0.228 -- 14% apart with almost entirely overlapping ranges. There is no
exposure shift between the splits. Anyone planning around a 4x domain gap would have been
planning around nothing.

ALSO RETRACTED: a claim that sat_mask values top out at 38-83 on train and run higher on
test. Both halves were first-six artifacts. Across forty the peak value ranges 0-254 on
BOTH splits, median 132 on train against 114 on test -- so if anything the additive source
is slightly larger on the split that did not have it applied, and the value range
corroborates nothing.

DESIGN NOTE for the differential test, which must run on test: saturation there is sparse
in two dimensions. Eleven of forty cases carry any, and the median saturated share is
0.0000% even on test, with a maximum of 2.426%. So the test must POOL pixels across cases;
a per-case statistic medianed over cases would return "no saturation effect" on a split
that has one, because most cases contribute an empty set.

WHAT THE RIGHT INSTRUMENT LOOKS LIKE: an empirical null rather than a threshold. Render
the sharp image through the operator at two slightly different pose sets and measure
FLAT of the difference -- that is a purely geometric residual at this dataset's real
displacement and real image statistics, so it calibrates the leakage out instead of
assuming it away. Comparing the measured FLAT against that null is a valid test where
comparing it against a fixed number is not. That is the same machinery as the
operator-headroom study, which is an argument for building that first.

The rest of this docstring describes the original design and is retained because the
reasoning is what led to the defect being findable.


Our operator is exactly linear in intensity -- `operator.py` contains no CRF, no gamma,
no saturation handling; every clamp in it is on coordinates or indices. So if the
dataset's synthesis applied any camera pipeline, that error has nowhere to go but into
the measured discrepancy rms(H x_true - y), and a calibration correction would be asked
to compensate for a radiometric model that is simply absent.

This matters because it decides where to invest. The whole calibration-refinement
direction assumes the discrepancy is geometric -- pose error, timing, motion scale. If a
material share is radiometric instead, that direction is aimed at the wrong term, and it
would also explain the irreducible floor that no pose density reduced.

Computes no restorations: one render per case from the true sharp image, no checkpoint.

THREE DISCRIMINATORS, all from that single render. Each is near-orthogonal to the
confound that defeats a plain luminance split -- geometric residual scales with the local
image gradient, and gradient magnitude correlates with luminance in natural images, so
binning by brightness alone cannot separate a radiometric effect from a geometric one
sitting in textured bright areas.

  FLAT     Geometric error in a locally uniform patch is zero BY CONSTRUCTION: warping a
           constant region by any pose error produces no residual. So discrepancy
           surviving on low-gradient pixels is not geometric. Reported as the ratio of
           flat-region rms to global rms.

  SIGNED   An unmodelled monotone nonlinearity biases the residual systematically one way
           within an intensity band; geometric error is locally near zero-mean. So the
           SIGN carries the information and the magnitude does not. Reported as the
           largest per-bin |mean| in standard errors.

  CLIP     Clipping is the one radiometric effect that is a bright-end phenomenon.
           Reported as the share of squared residual falling on railed pixels against
           the area share of those pixels -- disproportion is the signal.

Note on direction: a gamma or CRF mismatch bites hardest where the encoding curve is
steepest, which for sRGB-like transfer is in the SHADOWS. An analysis expecting
radiometric error in the highlights would miss the most likely culprit, so the signed
test is reported per bin across the whole range rather than summarised as a slope.

FLAT is the primary reading and SIGNED is corroboration, because SIGNED has a known
failure mode the selfcheck pins: shifting an image with a global intensity trend aligned
with the motion produces a constant-sign residual from pure geometry. FLAT cannot be
fooled that way, since the argument that geometry produces nothing on a uniform patch
does not depend on the image's statistics.

    uv run --frozen python examples/discrepancy_origin.py --limit 12 --output runs/origin.json
    uv run --frozen python examples/discrepancy_origin.py --selfcheck
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import gyrorestore
from gyrorestore.baselines import gradient
from gyrorestore.input_audit import LUMA, K
from gyrorestore.intake import provenance, sha256
from gyrorestore.motion_field import generate

# Fixed before the run. FLAT_PERCENTILE selects the "locally uniform" set; BINS splits the
# predicted intensity range for the signed test; RAIL is how close to 1.0 counts as railed.
FLAT_PERCENTILE = 10.0
BINS = 8
RAIL = 0.99
# Decision thresholds, fixed here so the reading cannot be chosen after seeing the numbers.
FLAT_GEOMETRIC = 0.30
FLAT_RADIOMETRIC = 0.70
SOURCES = ("operator.py", "motion_field.py", "baselines.py", "input_audit.py")


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def describe_rule():
    """Render the reading from the constants that implement it, so neither can drift."""
    return (
        f"FLAT DECIDES: rms on the lowest {FLAT_PERCENTILE:g}% of |grad x_true| divided by "
        f"global rms. Below {FLAT_GEOMETRIC} reads geometric, above {FLAT_RADIOMETRIC} "
        "radiometric, between mixed. Geometric error on a locally uniform patch is zero by "
        "construction, so anything surviving there is not geometric, and that argument does "
        "not depend on the image's statistics. Calibrated on synthetic fields of known "
        "cause: 0.114 for a one-pixel shift against 0.999 for a gamma mismatch. "
        f"REPORTED WITHOUT WEIGHT: SIGNED, the largest per-bin |mean|/rms over {BINS} "
        "predicted-intensity bins, which failed the same calibration (0.748 for pure "
        "geometry) because directional structure produces a signed residual at every edge; "
        f"and CLIP, the squared-residual share on pixels at or above {RAIL} divided by "
        "their area share, which has no synthetic calibration here. No restoration is "
        "computed and no quality metric is consulted"
    )


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def discriminate(predicted, observed, sharp, mask):
    """All three discriminators from one residual field. Pure; the selfcheck drives it."""
    residual = (predicted - observed)[mask]
    edges = gradient(torch.from_numpy(sharp)).numpy()
    magnitude = np.sqrt((edges**2).sum(0))[mask]
    intensity = predicted[mask]

    flat = magnitude <= np.percentile(magnitude, FLAT_PERCENTILE)
    global_rms = float(np.sqrt(np.mean(residual**2)))
    flat_rms = float(np.sqrt(np.mean(residual[flat] ** 2)))

    edges_of_bins = np.linspace(intensity.min(), intensity.max(), BINS + 1)
    per_bin = []
    for low, high in zip(edges_of_bins[:-1], edges_of_bins[1:], strict=True):
        inside = (intensity >= low) & (intensity < high if high < edges_of_bins[-1] else True)
        if inside.sum() < 32:
            continue
        values = residual[inside]
        # Effect size, not significance. With 10^5 to 10^6 pixels a t-statistic makes any
        # negligible bias "significant", so it cannot discriminate at these sample sizes.
        # |mean| / rms is scale-free and bounded by 1: a pure monotone nonlinearity puts
        # nearly all the residual into the bias and approaches 1; zero-mean geometric
        # error approaches 0.
        spread = float(np.sqrt(np.mean(values**2)))
        per_bin.append(
            {
                "centre": float((low + high) / 2),
                "count": int(inside.sum()),
                "mean": float(values.mean()),
                "bias_fraction": float(abs(values.mean()) / spread) if spread > 0 else 0.0,
            }
        )

    railed = (intensity >= RAIL) | (observed[mask] >= RAIL)
    area_share = float(railed.mean())
    mass_share = float((residual[railed] ** 2).sum() / (residual**2).sum()) if railed.any() else 0.0
    return {
        "global_rms": global_rms,
        "flat_rms": flat_rms,
        "flat_ratio": flat_rms / global_rms if global_rms > 0 else float("nan"),
        "signed_bias_fraction": max((b["bias_fraction"] for b in per_bin), default=0.0),
        "per_bin": per_bin,
        "clip_area_share": area_share,
        "clip_mass_share": mass_share,
        "clip_disproportion": mass_share / area_share if area_share > 0 else 0.0,
    }


def decide(flat_ratio, signed_bias, clip_disproportion):
    """Read the discrepancy's origin. FLAT decides; the other two are reported only.

    SIGNED was calibrated against synthetic fields of known cause and FAILED to separate
    them: 0.748 for a pure one-pixel geometric shift against 1.000 for a gamma mismatch.
    The reason is structural rather than fixable by a threshold -- any image with
    directional structure produces a signed residual at its edges under a shift, so the
    bias fraction is high for geometry too. It is kept in the report as a descriptor and
    carries no weight in the verdict. CLIP has no synthetic calibration here either.

    FLAT is the only one that earned a decision role, and it separates 0.114 against
    0.999 on the same pair. It also reads a shifted intensity ramp correctly at 0.079,
    which is the case that most badly fools SIGNED -- so the discriminator that survives
    is the one whose argument does not depend on the image's statistics.
    """
    if flat_ratio < FLAT_GEOMETRIC:
        verdict = "GEOMETRIC: discrepancy collapses on uniform regions, where geometry cannot act"
    elif flat_ratio > FLAT_RADIOMETRIC:
        verdict = "RADIOMETRIC: discrepancy survives where geometry cannot produce any"
    else:
        verdict = "MIXED: neither cause accounts for the discrepancy alone"
    return (
        f"{verdict} (FLAT {flat_ratio:.3f}); reported without weight: "
        f"SIGNED {signed_bias:.3f} (uncalibrated, high for geometry too), "
        f"CLIP {clip_disproportion:.2f}x"
    )


def selfcheck():
    """Drive the discriminators on synthetic fields whose cause is known by construction.

    The test image is piecewise-constant in horizontal bands at four brightness levels,
    with texture added in the middle vertical third. That gives flat regions at several
    intensities and no global intensity trend, so FLAT and SIGNED are each exercised
    without the other's confound.
    """
    rng = np.random.default_rng(0)
    size = 160
    sharp = np.zeros((size, size), np.float32)
    for index, level in enumerate((0.15, 0.40, 0.65, 0.90)):
        sharp[index * size // 4 : (index + 1) * size // 4] = level
    third = slice(size // 3, 2 * size // 3)
    sharp[:, third] += rng.normal(0, 0.04, (size, size // 3)).astype(np.float32)
    mask = np.ones((size, size), bool)

    # Geometric: a one-pixel shift. Zero where the image is flat, zero-mean where it is not.
    geometric = discriminate(np.roll(sharp, 1, axis=1), sharp, sharp, mask)
    assert geometric["flat_ratio"] < FLAT_GEOMETRIC, geometric["flat_ratio"]
    assert "GEOMETRIC" in decide(geometric["flat_ratio"], geometric["signed_bias_fraction"], 1.0)

    # Radiometric: a gamma mismatch. Acts everywhere including flat regions, and signed.
    radiometric = discriminate(np.clip(sharp, 0, 1) ** 1.1, sharp, sharp, mask)
    assert radiometric["flat_ratio"] > FLAT_RADIOMETRIC, radiometric["flat_ratio"]
    assert "RADIOMETRIC" in decide(
        radiometric["flat_ratio"], radiometric["signed_bias_fraction"], 1.0
    )
    # The bias must be consistently signed rather than cancelling across bins.
    means = [b["mean"] for b in radiometric["per_bin"]]
    assert all(m < 0 for m in means) or all(m > 0 for m in means), means

    # SIGNED FAILS CALIBRATION, pinned so it cannot quietly acquire a decision role.
    # A pure geometric shift already reads 0.748 against the gamma case's 1.000, because
    # directional structure produces a signed residual at every edge under a shift. The
    # separation is not there to threshold.
    assert geometric["signed_bias_fraction"] > 0.5, "SIGNED's failure to separate changed"
    assert radiometric["signed_bias_fraction"] > geometric["signed_bias_fraction"]

    # And FLAT survives the case that most badly fools SIGNED: a shifted intensity ramp is
    # pure geometry, SIGNED calls it 1.000, FLAT correctly reads it as geometric.
    ramp = np.tile(np.linspace(0.05, 0.95, size, dtype=np.float32), (size, 1))
    fooled = discriminate(np.roll(ramp, 1, axis=1), ramp, ramp, mask)
    assert fooled["signed_bias_fraction"] > 0.9, "the ramp failure mode changed"
    assert "GEOMETRIC" in decide(fooled["flat_ratio"], fooled["signed_bias_fraction"], 1.0)

    # DEFECT ONE: the stencil is one-sided. The pixel after an edge has zero forward
    # difference and carries the full residual, so the zero-gradient set is not protected
    # from geometry even at a single pixel of displacement.
    step = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]], np.float32)
    edges = np.sqrt((gradient(torch.from_numpy(step)).numpy() ** 2).sum(0))
    leaked = (np.roll(step, 1, axis=1) - step)[edges == 0]
    assert np.abs(leaked).max() > 0.5, "the one-sided stencil leak changed"

    # DEFECT TWO: on finite flat blocks -- where a shift can carry an edge into a patch
    # interior, as a real blur does -- the zero-gradient set carries the whole residual.
    # The original calibration could not see this: its bands ran along the shift axis, so
    # no edge ever crossed into one. That was a property of the test image, not the method.
    blocks = np.zeros((256, 256), np.float32)
    for corner in range(0, 256, 40):
        blocks[corner : corner + 20] = 0.8
        blocks[:, corner : corner + 20] = np.maximum(blocks[:, corner : corner + 20], 0.3)
    block_edges = np.sqrt((gradient(torch.from_numpy(blocks)).numpy() ** 2).sum(0)) == 0
    moved = np.roll(blocks, 12, axis=1) - blocks
    unprotected = float(np.sqrt(np.mean(moved[block_edges] ** 2))) / float(
        np.sqrt(np.mean(moved**2))
    )
    assert unprotected > 0.9, (
        f"the zero-gradient set now excludes geometry ({unprotected:.3f} of global rms); "
        "the probe does not become valid by this assertion failing"
    )

    # DEFECT THREE, asserted so it cannot be forgotten or quietly "fixed" into validity.
    # FLAT must rise with displacement on pure geometry. If this ever stops holding, the
    # flat-set selection has changed and the probe's validity must be re-established --
    # it does not become valid by the assertion failing.
    wide = np.zeros((512, 512), np.float32)
    for index, level in enumerate((0.15, 0.40, 0.65, 0.90)):
        wide[index * 128 : (index + 1) * 128] = level
    band = slice(170, 341)
    wide[:, band] += rng.normal(0, 0.04, (512, 171)).astype(np.float32)
    broad = np.ones((512, 512), bool)
    near = discriminate(np.roll(wide, 2, axis=1), wide, wide, broad)["flat_ratio"]
    far = discriminate(np.roll(wide, 32, axis=1), wide, wide, broad)["flat_ratio"]
    assert far > 2 * near, (
        "FLAT no longer inflates with displacement on pure geometry; the probe's "
        f"invalidity claim rests on that ({near:.3f} at 2 px against {far:.3f} at 32 px)"
    )
    print(
        f"DEFECTS CONFIRMED: one-sided stencil leaks {np.abs(leaked).max():.2f}; the "
        f"zero-gradient set carries {unprotected:.3f} of the geometric residual; FLAT is "
        f"{near:.3f} at 2 px against {far:.3f} at 32 px while this dataset moves 43-82 px."
    )
    print("rule:", describe_rule())
    print(
        "\nselfcheck OK on the synthetic constructions: geometric read as geometric, "
        "radiometric as radiometric, SIGNED pinned as non-discriminating."
    )
    # The invalidity is the last thing printed, because it is the last thing that should
    # be read. An earlier version closed on "selfcheck OK ... FLAT robust to the ramp",
    # a reassuring summary on a probe the same run had just declared unusable.
    print(
        "*** BUT THE PROBE IS STILL NOT VALID ON THIS DATASET: the three defects above "
        "are confirmed, not fixed. Do not read its verdict. ***"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return

    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    print("rule:", describe_rule(), "\n")

    sharp_dir, blur_dir = args.root / "train/sharp", args.root / "train/avg_blur"
    ids = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())
    # Evenly spaced across the split, NOT the first N. Taking the head is what produced
    # four of five over-claims in this line of work: the first six cases of the test split
    # happen to be dark, which manufactured a "four-fold exposure difference" between the
    # splits that does not exist across forty. select_spacing.py and
    # pose_density_deficit.py keep their first-N rule because it is preregistered and
    # verifiable; the cost is that the head of a split can be unrepresentative, so those
    # runs must report spread. Here there is no frozen rule to preserve.
    ids = [
        ids[index] for index in np.linspace(0, len(ids) - 1, min(args.limit, len(ids))).astype(int)
    ]
    start_file = args.root / "train/GyroBlur-Synth_train_starting_point.txt"
    starts = [int(x) for x in start_file.read_text().split()]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])

    records = []
    print(f"{'case':9}{'rms':>10}{'flat rms':>10}{'FLAT':>8}{'SIGNED':>8}{'CLIP':>8}{'area':>8}")
    for case in ids:
        sharp = luminance(sharp_dir / f"{case}.png")
        observed = luminance(blur_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        operator = field.operator()
        mask = operator.mask.numpy()
        with torch.no_grad():
            predicted = operator.forward(torch.from_numpy(sharp)[None]).numpy()[0]
        entry = discriminate(predicted, observed, sharp, mask)
        entry["case"] = case
        records.append(entry)
        print(
            f"{case:9}{entry['global_rms']:10.5f}{entry['flat_rms']:10.5f}"
            f"{entry['flat_ratio']:8.3f}{entry['signed_bias_fraction']:8.3f}"
            f"{entry['clip_disproportion']:8.2f}{entry['clip_area_share'] * 100:7.2f}%",
            flush=True,
        )

    flat = float(np.median([r["flat_ratio"] for r in records]))
    signed = float(np.median([r["signed_bias_fraction"] for r in records]))
    clip = float(np.median([r["clip_disproportion"] for r in records]))
    verdict = decide(flat, signed, clip)
    print(f"\nmedian FLAT {flat:.3f}   SIGNED {signed:.3f} bias fraction   CLIP {clip:.2f}x")
    print(f"VERDICT: {verdict}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "scope": "is the forward-model discrepancy geometric or radiometric; "
                "no restoration, no quality metric",
                "rule": describe_rule(),
                "source_hashes": recorded_sources,
                "provenance": recorded_provenance,
                "summary": {
                    "flat_ratio_median": flat,
                    "signed_bias_fraction_median": signed,
                    "clip_disproportion_median": clip,
                    "verdict": verdict,
                },
                "rows": records,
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
