#!/usr/bin/env python3
"""Does the benefit of denser pose sampling shrink where the forward floor is already low?

The over-fitting mechanism predicts it should. Denser sampling removes forward-model error
that was standing between the solver and the noise, so at a fixed sigma it converts into
extra over-fitting -- measured directly elsewhere, where the 129-pose arm sat 12.4% below
the injected noise against the 33-pose arm's 9.5%. Where the floor is already low there is
little model error to remove, so the help is small and the harm is not.

That predicts a NEGATIVE relation between a case's nine-pose floor and the gain density
buys it. It matters because the spacing selection runs at sigma=0.01, a value measured to
understate forward-model error, and the mis-specification penalises the denser arms
specifically. If the relation holds, the selected spacing is conditional on that sigma and
biased toward coarser, so it cannot be frozen before sigma is re-derived.

Path length is the confound and is reported: a longer path makes nine poses more
inadequate, raising both the floor and the benefit, which masks a negative relation. The
partial correlation removes it linearly.

EXPLORATORY SUPPORT, NOT THE DECIDING TEST. The operational question is whether the
selected spacing changes when sigma changes, and that is settled by re-running the
selection at the re-derived sigma on the same cases: within design, binary outcome,
no power problem. This between-case correlation is a proxy for it, and a weak one --
even a clean negative would show the coupling is detectable across cases, not that it
moves the decision. Whatever verdict this returns, the re-selection is the evidence
the spacing record should rest on.

It is also underpowered at any n worth running: the largest partial observed is -0.32,
which first excludes zero at about n=40 and only marginally, at [-0.577,-0.005].

Computes no restorations. It reads the spacing selection's own report and measures the
nine-pose floors from the pairs, so it needs no checkpoint and adds no model error of its
own.

    uv run --frozen python examples/density_floor_coupling.py --report runs/spacing-selection.json
    uv run --frozen python examples/density_floor_coupling.py --selfcheck
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats

import gyrorestore
from gyrorestore.input_audit import LUMA, K
from gyrorestore.intake import provenance, sha256
from gyrorestore.motion_field import generate

DENSEST, COARSEST, INCUMBENT = "2.0px", "4.0px", "nine"
# Fixed before the run that decides: the partial correlation's interval must exclude
# zero on the negative side. Stated because the partial has already been on both sides
# of zero across two sample sizes, so without a criterion written down first, whichever
# sign lands can be read as the answer.
CONFIDENCE = 0.95
DECIDING = "vs_floor_given_path"
SOURCES = ("motion_field.py", "operator.py", "input_audit.py")


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def floors(root, cases):
    """||H_9 x_true - y|| per case, on each case's own valid support."""
    starts = [
        int(x) for x in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])
    measured = {}
    for case in cases:
        sharp = luminance(root / f"train/sharp/{case}.png")
        blur = luminance(root / f"train/avg_blur/{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        operator = field.operator()
        mask = operator.mask.numpy()
        with torch.no_grad():
            predicted = operator.forward(torch.from_numpy(sharp)[None]).numpy()[0]
        measured[case] = float(np.sqrt(np.mean(((predicted - blur)[mask]) ** 2)))
    return measured


def partial(x, y, z):
    """Correlation of x and y with z linearly removed, with a Fisher-z interval.

    One control variable costs one degree of freedom beyond the usual n-3, so the
    interval is wider than the raw correlation's at the same n. That difference is
    the point: the criterion is about whether the relation is resolvable at this
    scale, and pretending the control was free would overstate the resolution.
    """
    residual = [values - np.polyval(np.polyfit(z, values, 1), z) for values in (x, y)]
    r, p = stats.pearsonr(*residual)
    df = len(x) - 4
    if df < 1 or abs(r) >= 1:
        return r, p, [float("nan"), float("nan")]
    half = stats.norm.ppf(0.5 + CONFIDENCE / 2) / np.sqrt(df)
    low, high = np.tanh(np.arctanh(r) - half), np.tanh(np.arctanh(r) + half)
    return r, p, [float(low), float(high)]


def decide(entry):
    """Detected only if the deciding interval lies entirely below zero.

    A null does NOT mean the mechanism is absent. The over-fitting it predicts was
    measured directly and within case -- the 129-pose arm sat 12.4% below the injected
    noise against the 33-pose arm's 9.5%, 12 of 12 -- so what a null rules out is this
    between-case relation being resolvable at this sample size, nothing more. Net
    benefit is floor reduction minus over-fitting penalty and both terms vary with path
    length and whatever else, so the floor alone need not predict the net even where
    the over-fitting term is real.
    """
    low, high = entry[DECIDING]["ci"]
    if not np.isfinite([low, high]).all():
        return "undetermined", "too few cases to interval-estimate the partial"
    if high < 0:
        return "detected", f"partial correlation interval [{low:+.3f},{high:+.3f}] below zero"
    if low > 0:
        return "opposite", (
            f"partial correlation interval [{low:+.3f},{high:+.3f}] above zero; density "
            "helps MORE where the floor is low, which the mechanism does not predict"
        )
    return "undetected", (
        f"partial correlation interval [{low:+.3f},{high:+.3f}] spans zero: the "
        "between-case relation is not resolvable at this sample size. Not evidence "
        "the mechanism is absent -- that was measured directly and within case."
    )


def resolvable(n):
    """Smallest partial correlation magnitude this criterion can detect at n cases.

    Reported because the interval is wide: at 30 cases the criterion cannot fire on
    anything weaker than about -0.37, so a null says the relation is not strong, which
    is a much weaker statement than the relation is not there.
    """
    if n - 4 < 1:
        return float("nan")
    return float(np.tanh(stats.norm.ppf(0.5 + CONFIDENCE / 2) / np.sqrt(n - 4)))


def describe_rule():
    """Render the criterion from the constants decide() uses, so it cannot drift."""
    return (
        f"the {int(CONFIDENCE * 100)}% interval on the partial correlation of floor "
        "against density benefit, path length controlled, must lie entirely below zero "
        "to count as detecting the relation; an interval spanning zero means it is not "
        "resolvable at this sample size, which is not evidence of absence"
    )


def analyse(floor, path, benefit):
    """Every relation the prediction needs, plus the confound that would mask it."""
    result = {"n": len(floor)}
    for label, values in benefit.items():
        pearson, p_pearson = stats.pearsonr(floor, values)
        spearman, p_spearman = stats.spearmanr(floor, values)
        r_partial, p_partial, ci = partial(floor, values, path)
        result[label] = {
            "vs_floor": {"pearson": pearson, "p": p_pearson},
            "vs_floor_spearman": {"rho": spearman, "p": p_spearman},
            "vs_path": dict(zip(("pearson", "p"), stats.pearsonr(path, values), strict=True)),
            DECIDING: {"pearson": r_partial, "p": p_partial, "ci": ci},
            "negative_cases": int((values < 0).sum()),
        }
        verdict, reason = decide(result[label])
        result[label]["verdict"] = verdict
        result[label]["verdict_reason"] = reason
    result["floor_vs_path"] = float(stats.pearsonr(floor, path)[0])
    result["smallest_resolvable_partial"] = resolvable(len(floor))
    return result


def report(result, cases, floor, benefit):
    order = np.argsort(floor)
    rank = {cases[i]: k + 1 for k, i in enumerate(order)}
    for label, values in benefit.items():
        entry = result[label]
        print(f"\n{label}   n={result['n']}")
        print(
            f"  vs floor          r={entry['vs_floor']['pearson']:+.3f}"
            f"  p={entry['vs_floor']['p']:.3f}"
        )
        print(
            f"  vs floor (rank)   rho={entry['vs_floor_spearman']['rho']:+.3f}"
            f"  p={entry['vs_floor_spearman']['p']:.3f}"
        )
        print(
            f"  vs path           r={entry['vs_path']['pearson']:+.3f}"
            f"  p={entry['vs_path']['p']:.3f}"
        )
        print(
            f"  vs floor | path   r={entry[DECIDING]['pearson']:+.3f}"
            f"  p={entry[DECIDING]['p']:.3f}"
            f"  {int(CONFIDENCE * 100)}% CI "
            f"[{entry[DECIDING]['ci'][0]:+.3f},{entry[DECIDING]['ci'][1]:+.3f}]"
        )
        reversed_cases = [cases[i] for i, v in enumerate(values) if v < 0]
        print(f"  verdict: {entry['verdict'].upper()} -- {entry['verdict_reason']}")
        print(
            "  density loses in: "
            + (
                ", ".join(f"{c} (floor rank {rank[c]}/{result['n']})" for c in reversed_cases)
                or "no case"
            )
        )
    print(f"\nconfound: floor vs path r={result['floor_vs_path']:+.3f}")
    print(
        f"power: at n={result['n']} this criterion cannot fire below "
        f"r={-result['smallest_resolvable_partial']:+.3f}, so a null means the relation "
        "is not strong, not that it is not there"
    )


def selfcheck():
    """A relation the confound hides must show up once the confound is removed."""
    rng = np.random.default_rng(0)
    path = rng.uniform(40, 85, 40)
    floor = 0.02 + 0.0002 * (path - 60) + rng.normal(0, 0.001, 40)
    # Benefit rises with path and falls with floor, the two pulling against each other.
    values = 0.002 * (path - 60) - 3.0 * (floor - 0.02) + rng.normal(0, 0.002, 40)
    result = analyse(floor, path, {"planted": values})
    entry = result["planted"]
    assert entry["vs_path"]["pearson"] > 0.5, entry
    assert entry[DECIDING]["pearson"] < -0.5, entry
    assert entry["verdict"] == "detected", entry
    # The raw floor correlation is the one that misleads: masked by path, it reads weaker
    # than the partial and can even take the wrong sign.
    assert entry["vs_floor"]["pearson"] > entry[DECIDING]["pearson"], entry
    assert result["n"] == 40 and abs(result["floor_vs_path"]) > 0.5
    flat = analyse(floor, path, {"none": rng.normal(0, 0.002, 40)})["none"]
    assert abs(flat[DECIDING]["pearson"]) < 0.4, flat
    # A null must read as unresolvable, never as the mechanism being absent.
    assert flat["verdict"] == "undetected", flat
    assert "not evidence the mechanism is absent" in flat["verdict_reason"].lower(), flat
    # And a relation running the other way must not be reported as a null.
    opposite = analyse(floor, path, {"flip": -values})["flip"]
    assert opposite["verdict"] == "opposite", opposite
    # Too few cases to interval-estimate must say so rather than assert a null.
    tiny = analyse(floor[:4], path[:4], {"tiny": values[:4]})["tiny"]
    assert tiny["verdict"] == "undetermined", tiny
    assert resolvable(30) > resolvable(60), "more cases must resolve more"
    assert np.isnan(resolvable(4)), "too few cases has no resolvable magnitude"
    assert abs(resolvable(30) - 0.366) < 0.01, resolvable(30)
    print("rule:", describe_rule())
    print(f"at n=30 the criterion needs r <= {-resolvable(30):+.3f}")
    print("selfcheck passed: confound seen through, and all four verdicts reachable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--report", type=Path, help="select_spacing.py output")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if args.report is None:
        parser.error("--report is required unless --selfcheck")

    # Captured before any compute, not at write time: a file edited while the run is in
    # flight would otherwise be hashed in its edited state and the report would name code
    # that never ran. That is not hypothetical -- select_spacing.py was edited mid-run
    # earlier, harmlessly, and would have recorded the wrong hash had it carried this then.
    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    rows = json.loads(args.report.read_text())["rows"]
    cases = [row["case"] for row in rows]
    measured = floors(args.root, cases)
    floor = np.array([measured[case] for case in cases])
    path = np.array([row["path_length_px"] for row in rows])
    benefit = {
        f"d({DENSEST} - {INCUMBENT})": np.array(
            [row[DENSEST]["ssim"] - row[INCUMBENT]["ssim"] for row in rows]
        ),
        f"d({DENSEST} - {COARSEST})": np.array(
            [row[DENSEST]["ssim"] - row[COARSEST]["ssim"] for row in rows]
        ),
    }

    print("{:8}{:>9}{:>8}".format("case", "floor", "path") + "".join(f"{k:>18}" for k in benefit))
    for index, case in enumerate(cases):
        print(
            f"{case:8}{floor[index]:9.5f}{path[index]:8.1f}"
            + "".join(f"{values[index]:+18.4f}" for values in benefit.values())
        )

    result = analyse(floor, path, benefit)
    report(result, cases, floor, benefit)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "scope": "does density help less where the forward floor is already low",
                    "standing": (
                        "exploratory support, not deciding. The operational question -- "
                        "whether the selected spacing changes when sigma changes -- is "
                        "settled by re-running the selection at the re-derived sigma on "
                        "the same cases. This result should not carry weight in the "
                        "spacing record either way."
                    ),
                    "prediction": "negative floor-to-benefit relation, from the over-fitting "
                    "mechanism; sigma in the source report was fixed at its value, not tuned",
                    "rule": describe_rule(),
                    "source_report": str(args.report),
                    "source_hashes": recorded_sources,
                    "provenance": recorded_provenance,
                    "rows": [
                        {
                            "case": case,
                            "floor": float(floor[i]),
                            "path_length_px": float(path[i]),
                            **{k: float(v[i]) for k, v in benefit.items()},
                        }
                        for i, case in enumerate(cases)
                    ],
                    "summary": result,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
