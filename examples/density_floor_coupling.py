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
from gyrorestore.intake import sha256
from gyrorestore.motion_field import generate

DENSEST, COARSEST, INCUMBENT = "2.0px", "4.0px", "nine"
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
    """Correlation of x and y with z linearly removed from both."""
    residual = [values - np.polyval(np.polyfit(z, values, 1), z) for values in (x, y)]
    return stats.pearsonr(*residual)


def analyse(floor, path, benefit):
    """Every relation the prediction needs, plus the confound that would mask it."""
    result = {"n": len(floor)}
    for label, values in benefit.items():
        pearson, p_pearson = stats.pearsonr(floor, values)
        spearman, p_spearman = stats.spearmanr(floor, values)
        r_partial, p_partial = partial(floor, values, path)
        result[label] = {
            "vs_floor": {"pearson": pearson, "p": p_pearson},
            "vs_floor_spearman": {"rho": spearman, "p": p_spearman},
            "vs_path": dict(zip(("pearson", "p"), stats.pearsonr(path, values), strict=True)),
            "vs_floor_given_path": {"pearson": r_partial, "p": p_partial},
            "negative_cases": int((values < 0).sum()),
        }
    result["floor_vs_path"] = float(stats.pearsonr(floor, path)[0])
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
            f"  vs floor | path   r={entry['vs_floor_given_path']['pearson']:+.3f}"
            f"  p={entry['vs_floor_given_path']['p']:.3f}"
        )
        reversed_cases = [cases[i] for i, v in enumerate(values) if v < 0]
        print(
            "  density loses in: "
            + (
                ", ".join(f"{c} (floor rank {rank[c]}/{result['n']})" for c in reversed_cases)
                or "no case"
            )
        )
    print(f"\nconfound: floor vs path r={result['floor_vs_path']:+.3f}")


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
    assert entry["vs_floor_given_path"]["pearson"] < -0.5, entry
    # The raw floor correlation is the one that misleads: masked by path, it reads weaker
    # than the partial and can even take the wrong sign.
    assert entry["vs_floor"]["pearson"] > entry["vs_floor_given_path"]["pearson"], entry
    assert result["n"] == 40 and abs(result["floor_vs_path"]) > 0.5
    flat = analyse(floor, path, {"none": rng.normal(0, 0.002, 40)})["none"]
    assert abs(flat["vs_floor_given_path"]["pearson"]) < 0.4, flat
    print("selfcheck passed: confound detected, partial recovers the planted relation")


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
                    "prediction": "negative floor-to-benefit relation, from the over-fitting "
                    "mechanism; sigma in the source report was fixed at its value, not tuned",
                    "source_report": str(args.report),
                    "source_hashes": source_hashes(),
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
