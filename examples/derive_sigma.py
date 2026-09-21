#!/usr/bin/env python3
"""Re-derive the assumed noise level from what the forward model actually leaves behind.

HQS is told a noise level and derives its stage penalties from it. We tell it sigma=0.01.
Measured on training pairs, the residual the TRUE sharp image leaves under our operator is
0.019 to 0.042 -- 1.4x to 6.0x larger. The excess is not sensor noise: it is
discretisation, interpolation, boundary handling and calibration error in the motion, all
of which the model cannot explain and all of which land in the same term. Kaipio and
Somersalo's approximation-error argument says to fold exactly that into the noise
statistics rather than pretend the model is exact.

Under-stating it has a measured consequence. The solver treats the observation as more
trustworthy than it is, matches it too closely, and drives its residual BELOW the noise --
9.5% and 12.4% below on the two arms of the pose-density diagnostic, which is only
possible if the noise realisation itself is being fitted.

TWO QUANTITIES, DERIVED DIFFERENTLY, AND THE DIFFERENCE IS THE POINT.

sigma is MEASURED, never tuned: the rms of H x_true - y over training pairs on the valid
support. It never consults output quality, so it cannot be fitted to the metric it will
later be judged by. Ground truth makes it measurable here and unavailable at inference,
which is why the estimate must be a single constant carried forward rather than a
per-case value: the floor correlates with path length at only r=+0.30, too weak to
predict a case's own floor from anything observable at test time.

The multiplier IS selected, by the discrepancy principle: the setting whose ACHIEVED
residual sits closest to the measured sigma. A solution whose residual is far below the
noise has fitted noise; far above, it has not fitted the signal. This selection also never
consults PSNR or SSIM. Those are reported as outcomes so the cost of the correction is
visible, and they select nothing.

    uv run --frozen python examples/derive_sigma.py --floors --limit 40
    uv run --frozen python examples/derive_sigma.py --sweep --checkpoint ircnn_gray.pth
    uv run --frozen python examples/derive_sigma.py --selfcheck
"""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import gyrorestore
from gyrorestore.input_audit import LUMA, K
from gyrorestore.intake import provenance, sha256
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions

# Densities the spacing work leaves open, plus the raw nine. sigma is measured at each
# because the operator's residual depends on how finely the path is sampled, and the
# density that will run is not yet settled.
DENSITIES = (None, 4.0, 3.0, 2.0)
# Fixed before the run: the summary that becomes sigma, and the multipliers swept.
AGGREGATE = "median"
# Geometric and wide, because the first sweep showed the original grid (0.25 to 4)
# was short by two orders of magnitude: every candidate landed 4x to 9x BELOW the
# measured sigma, so the rule would have selected the endpoint and reported a
# boundary as a match. Measured on case 000001, ratio scales as multiplier^0.296,
# which puts ratio 1 near 500. This grid brackets that; decide() now refuses to
# treat an endpoint as a selection, so a grid that misses again says so.
MULTIPLIERS = (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)
STAGES, CG_STEPS = 8, 300
SOURCES = ("motion_field.py", "operator.py", "penalty.py", "pnp.py", "spatial_profile.py")


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def describe_rule():
    """Render both rules from the constants that implement them, so neither can drift."""
    return (
        f"sigma is MEASURED, not selected: the {AGGREGATE} over training cases of "
        "rms(H x_true - y) on each case's valid support, one constant per pose density "
        f"in {['nine' if d is None else d for d in DENSITIES]}, because ground truth is "
        "unavailable at inference and the floor is too weakly predicted by any observable "
        "to justify a per-case value. The multiplier IS selected, by the discrepancy "
        f"principle: among {list(MULTIPLIERS)}, the one whose achieved residual "
        "||H x_hat - y|| has the smallest |ln(residual/sigma)|, evaluated at the measured "
        "sigma. An endpoint of that grid is NOT a selection -- it means the optimum lies "
        "outside the swept range and the grid must be widened. Neither rule consults "
        "PSNR or SSIM; those are reported as outcomes only"
    )


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def cpu_seconds():
    used = resource.getrusage(resource.RUSAGE_SELF)
    return used.ru_utime + used.ru_stime


def aggregate(values):
    return float(np.median(values) if AGGREGATE == "median" else np.mean(values))


def discrepancy(ratio):
    """How far a residual/sigma ratio departs from 1, measured multiplicatively.

    The quantity is a RATIO: bounded below by zero, unbounded above. Linear distance
    |r - 1| therefore compresses the whole over-fitting side into [0,1] while the
    under-fitting side runs to infinity, so a solution fitting a hundred times too hard
    scores 0.990 and beats one fitting twice too softly at 1.000. That biases the
    selector toward exactly the over-fitting this script exists to correct. Under |ln r|,
    0.5 and 2.0 are the same error in opposite directions and tie, which is the symmetry
    the rule claims.
    """
    return float("inf") if ratio <= 0 else abs(float(np.log(ratio)))


def select(rows):
    """Discrepancy principle: the achieved residual should match the measured sigma."""
    by_multiplier = {}
    for row in rows:
        by_multiplier.setdefault(row["multiplier"], []).append(row["residual_over_sigma"])
    scored = {m: discrepancy(aggregate(v)) for m, v in by_multiplier.items()}
    chosen = min(scored, key=lambda m: (scored[m], m))
    summary = ", ".join(f"{m}:{aggregate(v):.3f}" for m, v in sorted(by_multiplier.items()))
    # An endpoint winning means the optimum is outside the grid, not that the endpoint
    # matches. The first sweep would have returned multiplier 4 at a ratio of 0.245 and
    # called it the closest to 1, which is a boundary reported as a selection.
    if len(scored) > 1 and chosen in (min(scored), max(scored)):
        return None, (
            f"NO SELECTION: multiplier {chosen} is an endpoint of the swept grid, so the "
            f"discrepancy optimum lies outside it. Ratios were {summary}; widen the grid "
            "past that end and re-run rather than reading the endpoint as a match"
        )
    return chosen, (
        f"achieved residual / sigma is {aggregate(by_multiplier[chosen]):.3f} at "
        f"multiplier {chosen}, the closest to 1 among {summary}"
    )


def selfcheck():
    """The selector must follow the discrepancy, not the score, and refuse boundaries."""

    def grid(pairs):
        return [{"multiplier": m, "residual_over_sigma": r} for m, r in pairs]

    # Discrepancy decides, not quality: the interior arm at 0.98 must beat an endpoint
    # scoring twenty dB higher. Every case below uses a grid of three or more so the
    # winner can be interior, since a two-point grid is all boundary.
    chosen, _ = select(grid([(0.25, 0.55), (1.0, 0.98), (4.0, 1.90)]))
    assert chosen == 1.0, f"the best PSNR must not win on score alone: {chosen}"

    # Symmetry, on a pair that exercises it. Linear distance would give 0.5 against 1.0
    # and prefer the over-fitted arm; log gives an exact tie, resolved to the smaller.
    assert abs(discrepancy(0.5) - discrepancy(2.0)) < 1e-12, "a ratio metric must be log-symmetric"
    assert discrepancy(0.01) > discrepancy(2.0), "fitting 100x too hard must not beat 2x too soft"
    assert discrepancy(1.0) == 0.0 and discrepancy(0.0) == float("inf")

    # Bracketing pairs, where linear and log disagree. Both arms are interior, flanked by
    # deliberately bad endpoints, so the boundary guard cannot mask the comparison.
    # 0.5/2.0 is an exact tie under a log metric and resolves to the smaller multiplier;
    # the other two must go to the under-fitted arm, which linear distance would lose.
    for low, high, expected in ((0.6, 1.5, 2.0), (0.5, 2.0, 1.0), (0.7, 1.4, 2.0)):
        chosen, _ = select(grid([(0.25, 0.02), (1.0, low), (2.0, high), (256.0, 9.0)]))
        assert chosen == expected, (
            f"bracketing pair {low}/{high} chose {chosen}, expected {expected}"
        )

    # An exact tie resolves to the smaller multiplier, never by dict order.
    chosen, _ = select(grid([(0.25, 0.02), (1.0, 0.5), (4.0, 2.0), (256.0, 9.0)]))
    assert chosen == 1.0, "an exact tie must resolve deterministically to the smaller arm"

    # THE BOUNDARY CASE. These are the real ratios the first sweep produced on case
    # 000001 at the original grid: every candidate 4x to 9x below sigma, so the best is
    # the largest multiplier and the optimum is outside the grid. Reporting 4.0 as the
    # closest to 1 would be a boundary dressed as a selection.
    chosen, reason = select(
        grid([(0.25, 0.108), (0.5, 0.128), (1.0, 0.155), (2.0, 0.193), (4.0, 0.245)])
    )
    assert chosen is None, f"an endpoint winner is not a selection; got {chosen}"
    assert "NO SELECTION" in reason and "widen the grid" in reason, reason

    # The same must hold at the low end, or the guard only covers one direction.
    chosen, _ = select(grid([(1.0, 1.4), (4.0, 2.9), (16.0, 7.0)]))
    assert chosen is None, "an endpoint winner at the low end is also not a selection"

    assert abs(aggregate([1.0, 2.0, 30.0]) - 2.0) < 1e-12, "median, so one outlier cannot set sigma"
    print("rule:", describe_rule())
    print(
        "\nselfcheck OK: discrepancy over score, log-symmetric about 1, deterministic tie, "
        "endpoints refused at both ends"
    )


def cases(root, limit):
    sharp_dir, blur_dir = root / "train/sharp", root / "train/avg_blur"
    found = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())
    if not found:
        raise SystemExit("no complete training pairs on disk")
    # Evenly spaced across the split, NOT the head. The split is ordered by scene:
    # contiguous 12-frame blocks have mean luma from 0.124 to 0.351 with within-block sd
    # around 0.013-0.072 against an across-split sd of 0.103. So taking the head does not
    # merely bias the mean -- it collapses the effective sample size, because forty
    # contiguous frames carry closer to the information of a handful of scenes. Measured:
    # head[:40] has mean luma 0.3445 over a range of 0.132, against 0.2683 over 0.444
    # evenly spaced, so the head is 28% brighter across 30% of the population range.
    #
    # This file's committed rule fixes the statistic, the grid and the criterion, and says
    # nothing about WHICH training cases -- so first-N was an implementation detail here,
    # not a prespecification to protect. select_spacing.py and pose_density_deficit.py are
    # different: their rules name first-N-ascending explicitly, and that is kept.
    chosen = np.linspace(0, len(found) - 1, min(limit, len(found))).astype(int)
    return [found[index] for index in chosen], sharp_dir, blur_dir


def gyro(root):
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    return (
        starts,
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )


def floors(args):
    """Stage one: measure sigma at every candidate density. No checkpoint, no restoration."""
    ids, sharp_dir, blur_dir = cases(args.root, args.limit)
    starts, times, rates = gyro(args.root)
    print(f"{len(ids)} training pairs; sigma is the {AGGREGATE} of each column\n")
    labels = ["nine" if d is None else f"{d}px" for d in DENSITIES]
    print("case    " + "".join(f"{label:>12}" for label in labels))

    measured = {label: [] for label in labels}
    poses = {label: [] for label in labels}
    for case in ids:
        sharp = luminance(sharp_dir / f"{case}.png")
        blur = luminance(blur_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        line = f"{case:8}"
        for density, label in zip(DENSITIES, labels, strict=True):
            operator = field.operator(spacing=density, intrinsics=K)
            mask = operator.mask.numpy()
            with torch.no_grad():
                predicted = operator.forward(torch.from_numpy(sharp)[None]).numpy()[0]
            floor = float(np.sqrt(np.mean(((predicted - blur)[mask]) ** 2)))
            measured[label].append(floor)
            poses[label].append(len(operator.weights))
            line += f"{floor:12.5f}"
        print(line, flush=True)

    summary = {}
    print(f"\n{'density':>10}{'poses':>8}{'sigma':>10}{'min':>10}{'max':>10}{'vs 0.01':>10}")
    for label in labels:
        values = np.array(measured[label])
        sigma = aggregate(values)
        summary[label] = {
            "sigma": sigma,
            "mean_poses": float(np.mean(poses[label])),
            "min": float(values.min()),
            "max": float(values.max()),
            "spread": float(values.max() / values.min()),
            "ratio_to_assumed": sigma / 0.01,
        }
        print(
            f"{label:>10}{np.mean(poses[label]):8.1f}{sigma:10.5f}"
            f"{values.min():10.5f}{values.max():10.5f}{sigma / 0.01:9.2f}x"
        )
    # Report the RESOLVABLE reduction, not a share of the total. A share is a ratio of
    # differences of three medians, so it is the most sampling-sensitive number here: it
    # moved eleven points when the sampling changed from head to even, and bootstrapped
    # over the cases its interval spans sixteen points and exceeds 100% -- which is not a
    # rounding artifact but resamples in which the denominator's last step inverts. The
    # absolute steps with an interval on the unresolved one say more and survive.
    coarsest, finest = labels[1], labels[-1]
    paired = np.array([measured[coarsest], measured[finest]])
    rng = np.random.default_rng(0)
    draws = np.array(
        [
            np.diff(np.median(paired[:, rng.integers(0, len(ids), len(ids))], axis=1))[0]
            for _ in range(4000)
        ]
    )
    gap = summary[coarsest]["sigma"] - summary[finest]["sigma"]
    interval = [float(np.percentile(-draws, 2.5)), float(np.percentile(-draws, 97.5))]
    resolvable = {
        "first_step": {
            "from": labels[0],
            "to": coarsest,
            "reduction": summary[labels[0]]["sigma"] - summary[coarsest]["sigma"],
        },
        "remaining_step": {
            "from": coarsest,
            "to": finest,
            "reduction": gap,
            "ci95": interval,
            "resolved": bool(interval[0] > 0),
            "order_inverted_share": float((draws > 0).mean()),
        },
    }
    first = resolvable["first_step"]["reduction"]
    print(
        f"\nresolvable reduction: {labels[0]} to {coarsest} is {first:.5f}; all further "
        f"reduction to {finest} totals {gap:.5f}, 95% CI "
        f"[{interval[0]:+.5f},{interval[1]:+.5f}] -- "
        f"{'resolved' if interval[0] > 0 else 'INDISTINGUISHABLE FROM ZERO'} at "
        f"{len(ids)} cases"
    )
    return {
        "cases": ids,
        "per_case": measured,
        "summary": summary,
        "resolvable_reduction": resolvable,
    }


def sweep(args, sigmas):
    """Stage two: at the measured sigma, find the multiplier whose residual matches it."""
    ids, sharp_dir, blur_dir = cases(args.root, args.sweep_cases)
    starts, times, rates = gyro(args.root)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    label = "nine" if args.density is None else f"{args.density}px"
    sigma = sigmas[label]["sigma"]
    print(f"\ndensity {label}   measured sigma {sigma:.5f}   device {device}   {len(ids)} cases")
    print(f"{'case':8}{'mult':>7}{'residual':>11}{'res/sigma':>11}{'psnr':>9}{'ssim':>9}")

    rows, timings = [], []
    for case in ids:
        sharp = luminance(sharp_dir / f"{case}.png")
        blur = luminance(blur_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        built = field.operator(spacing=args.density, intrinsics=K)
        mask = built.mask
        numpy_mask = mask.numpy()
        operator = MotionBlur(
            built.homographies.to(device),
            built.weights.to(device),
            built.shape,
            mask=mask.to(device),
        )
        observed = torch.from_numpy(blur)[None].to(device)
        model = PenaltyHQS(
            load_stages(args.checkpoint, schedule(sigma, STAGES)[1], device=device),
            noise_sigma=sigma,
            cg_steps=CG_STEPS,
        ).to(device)
        started, started_cpu = time.monotonic(), cpu_seconds()
        for multiplier in MULTIPLIERS:
            with torch.no_grad():
                prediction, solves = model(
                    observed, operator, multiplier=multiplier, diagnostics=True
                )
                reblurred = operator.forward(prediction).cpu().numpy()[0]
            prediction = prediction.cpu().numpy()[0]
            residual = float(np.sqrt(np.mean(((reblurred - blur)[numpy_mask]) ** 2)))
            score = regions(prediction, sharp, numpy_mask)["full"]
            rows.append(
                {
                    "case": case,
                    "multiplier": multiplier,
                    "residual": residual,
                    "residual_over_sigma": residual / sigma,
                    "psnr_db": score["psnr_db"],
                    "ssim": score["ssim"],
                    "cg_iterations": [s.get("iterations") for s in solves],
                }
            )
            print(
                f"{case:8}{multiplier:7.2f}{residual:11.5f}{residual / sigma:11.3f}"
                f"{score['psnr_db']:9.3f}{score['ssim']:9.4f}",
                flush=True,
            )
        # Utilisation per case, recorded because the last long run on this machine failed
        # SILENTLY: alive, in uninterruptible wait, producing nothing, and only visible as
        # file mtimes falling behind the clock. CPU time against wall time collapses the
        # moment a run starts thrashing, so printing it makes the failure legible from the
        # log instead of requiring someone to think to look. LOW UTILISATION IS ONLY A
        # STALL SIGNAL FOR WORK THAT SHOULD BE CPU-BOUND: a network-bound download sits
        # near zero when perfectly healthy, and reading that as a stall is a mistake we
        # made on a fetch that was mid-transfer. This sweep is compute-bound, so the
        # number is interpretable here. No threshold is asserted --
        # the healthy value for MPS work here has never been measured, and inventing a
        # cutoff would be a number nobody calibrated.
        wall, used = time.monotonic() - started, cpu_seconds() - started_cpu
        timings.append({"case": case, "wall_s": wall, "cpu_s": used, "utilisation": used / wall})
        print(
            f"         wall {wall:6.1f}s   cpu {used:6.1f}s   "
            f"utilisation {used / wall * 100:5.1f}%",
            flush=True,
        )

    chosen, reason = select(rows)
    print(f"\nSELECTED multiplier: {chosen}\n  {reason}")
    # Spread beside the median, so a reader can tell a decisive pick from a coin flip.
    # With few cases the median carries real uncertainty; if the two best medians differ
    # by less than the spread within either, the selection turned on one case and the
    # report should show that rather than leave it to be reconstructed from the rows.
    print("  per-multiplier residual/sigma, median [min, max]:")
    spread = {}
    for multiplier in MULTIPLIERS:
        values = np.array([r["residual_over_sigma"] for r in rows if r["multiplier"] == multiplier])
        if not len(values):
            continue
        spread[multiplier] = {
            "median": aggregate(values),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        print(
            f"    mult {multiplier:<7} {aggregate(values):6.3f}  "
            f"[{values.min():.3f}, {values.max():.3f}]"
        )
    print("  quality is reported, not selected:")
    for multiplier in MULTIPLIERS:
        subset = [r for r in rows if r["multiplier"] == multiplier]
        print(
            f"    mult {multiplier:<5} psnr {aggregate([r['psnr_db'] for r in subset]):7.3f}"
            f"   ssim {aggregate([r['ssim'] for r in subset]):.4f}"
        )
    wall = np.array([t["wall_s"] for t in timings])
    used = np.array([t["utilisation"] for t in timings])
    return {
        "sigma": sigma,
        "density": label,
        "selected_multiplier": chosen,
        "selection_reason": reason,
        "discrepancy_spread": spread,
        # Kept in the report, not only printed. This is the first sweep to complete on this
        # machine, so it is the baseline a later run compares against, and a baseline that
        # lives in a terminal is not one anyone can consult. Recording the distribution is
        # also what makes deriving a threshold possible later from measurement rather than
        # from whatever someone happened to notice scrolling past.
        "timing": {
            "per_case": timings,
            "wall_s_median": float(np.median(wall)),
            "wall_s_min": float(wall.min()),
            "wall_s_max": float(wall.max()),
            "utilisation_median": float(np.median(used)),
            "utilisation_min": float(used.min()),
            "bound_by": "compute",
            "device": device,
            "utilisation_caveat": (
                "Utilisation is a stall signal only for work that should be CPU-bound. "
                "On mps the GPU does the work off the CPU clock, so a healthy "
                "compute-bound run sits far below one core -- measured here at 0.15, "
                "not 1.0. Reading this figure against a CPU-bound expectation would "
                "call a working run dead. Wall time per case is the device-independent "
                "signal: a stall shows as a case taking many times its predecessor."
            ),
            "note": "wall time per case is device-independent, so a stall shows as a case "
            "taking many times its predecessor whatever utilisation does on this hardware. "
            "Utilisation is a stall signal only because this run is compute-bound; for "
            "I/O-bound work a near-zero value is the healthy one, which is why the binding "
            "is recorded beside the measurement rather than left for a reader to assume",
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--limit", type=int, default=40, help="training pairs for the floors")
    parser.add_argument("--floors", action="store_true", help="stage one: measure sigma")
    parser.add_argument("--sweep", action="store_true", help="stage two: pick the multiplier")
    parser.add_argument("--checkpoint", type=Path, help="ircnn_gray.pth, stage two only")
    parser.add_argument("--density", type=float, help="spacing for stage two; omit for nine")
    parser.add_argument("--sweep-cases", type=int, default=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if not (args.floors or args.sweep):
        parser.error("choose --floors, --sweep, or --selfcheck")
    if args.sweep and args.checkpoint is None:
        parser.error("--sweep needs --checkpoint")

    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    print("rule:", describe_rule(), "\n")

    result = {
        "scope": "noise-level re-derivation on training data; sigma measured, multiplier "
        "selected by discrepancy, quality reported only",
        "rule": describe_rule(),
        "source_hashes": recorded_sources,
        "provenance": recorded_provenance,
    }
    if args.floors:
        result["floors"] = floors(args)
    if args.sweep:
        if args.floors:
            sigmas = result["floors"]["summary"]
        elif (
            args.output and args.output.exists() and "floors" in json.loads(args.output.read_text())
        ):
            # Carry the floors forward. Without this, a --sweep run that READ its sigmas
            # from this file would then overwrite the file without them, destroying the
            # measurement it depends on and leaving a report whose sigma has no provenance.
            existing = json.loads(args.output.read_text())
            result["floors"] = existing["floors"]
            sigmas = existing["floors"]["summary"]
        else:
            parser.error("--sweep needs --floors in the same run, or an --output holding them")
        result["sweep"] = sweep(args, sigmas)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Atomic: a death mid-write would truncate the file and take the floors
        # carried forward with it, on exactly the runs that have died silently before.
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        temporary = args.output.with_suffix(args.output.suffix + ".part")
        temporary.write_text(payload)
        os.replace(temporary, args.output)
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
