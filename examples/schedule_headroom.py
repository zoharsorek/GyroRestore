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
        f"{list(MULTIPLIERS)}. Reported with a {int(CONFIDENCE * 100)}% interval; an "
        "interval including zero means a global constant suffices and operator-conditioned "
        "scheduling has no problem to solve. PREDICTABILITY: Spearman correlation of "
        f"log2(per-case optimal multiplier) against each of {list(DESCRIPTORS)}. Cases whose "
        "argmax lands on a grid ENDPOINT are unresolved and are reported separately rather "
        "than counted, because an endpoint argmax is not a measurement of the optimum. "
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
    half = (
        stats.t.ppf(0.5 + CONFIDENCE / 2, len(gaps) - 1) * gaps.std(ddof=1) / np.sqrt(len(gaps))
        if len(gaps) > 1
        else float("nan")
    )
    headroom = {
        "global_best_multiplier": global_best,
        "mean_gap": float(gaps.mean()),
        "ci": [float(gaps.mean() - half), float(gaps.mean() + half)],
        "resolved": bool(len(gaps) > 1 and gaps.mean() - half > 0),
    }

    correlations = {}
    if len(interior) >= 4:
        target = np.log2([e["best_multiplier"] for e in interior])
        for name in DESCRIPTORS:
            values = np.array([e[name] for e in interior], float)
            if values.std() == 0:
                continue
            rho, p = stats.spearmanr(values, target)
            correlations[name] = {"spearman": float(rho), "p": float(p), "n": len(interior)}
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
        f"headroom of per-case tuning over it: {h['mean_gap']:+.4f} dB "
        f"[{h['ci'][0]:+.4f},{h['ci'][1]:+.4f}]  -> "
        + ("RESOLVED, per-case tuning helps" if h["resolved"] else "NOT RESOLVED")
    )
    print(f"per-case optima observed: {summary['distinct_optima']}")
    print(
        f"cases with argmax at a grid endpoint: {summary['endpoint_cases']} "
        f"(unresolved, excluded from correlations); interior: {summary['interior_cases']}"
    )
    if not summary["correlations"]:
        print("no correlations computed: fewer than four interior cases")
        return
    print("\npredictability of the per-case optimum from operator descriptors:")
    for name, entry in summary["correlations"].items():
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

    grid = (0.25, 1.0, 4.0, 16.0)
    # No headroom: every case peaks at the same interior multiplier.
    flat = {f"0000{i:02d}": {0.25: 18.0, 1.0: 20.0, 4.0: 19.0, 16.0: 17.0} for i in range(1, 7)}
    s = summarise(rows(flat), grid)
    assert s["headroom"]["mean_gap"] == 0.0 and not s["headroom"]["resolved"], s["headroom"]
    assert s["distinct_optima"] == [1.0]

    # Headroom present and perfectly predictable: the optimum tracks path length.
    varying = {}
    for index in range(1, 9):
        peak = 1.0 if index <= 4 else 4.0
        varying[f"0000{index:02d}"] = {m: 20.0 - abs(np.log2(m) - np.log2(peak)) for m in grid}
    s = summarise(rows(varying), grid)
    assert s["headroom"]["mean_gap"] > 0 and s["headroom"]["resolved"], s["headroom"]
    assert s["interior_cases"] == 8 and s["endpoint_cases"] == 0
    assert s["correlations"]["path_length_px"]["p"] < 0.05, s["correlations"]

    # Endpoint argmaxes must be excluded rather than counted as measurements.
    edged = {f"0000{i:02d}": {0.25: 22.0, 1.0: 20.0, 4.0: 19.0, 16.0: 17.0} for i in range(1, 7)}
    s = summarise(rows(edged), grid)
    assert s["endpoint_cases"] == 6 and s["interior_cases"] == 0, s
    assert s["correlations"] == {}, "endpoint-only samples must yield no correlation"

    print("rule:", describe_rule())
    print(
        "\nselfcheck OK: no-headroom detected, headroom-with-signal detected, "
        "endpoint argmaxes excluded rather than counted"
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
