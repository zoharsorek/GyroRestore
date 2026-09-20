#!/usr/bin/env python3
"""Execute Protocol 014's re-specified uncertainty comparison.

Runs the `none` / `diagonal` / `structured` arms at the frozen configuration and applies
the frozen decision rule. Every parameter and every threshold here is read from the
protocol, not chosen at runtime:

  noise_std     0.0005   the criterion's selection over the enumerated sweep
  eval_samples  400      sized for the +0.30 dB margin at the observed paired sd
  train_samples 16       unchanged from Protocol 001
  superiority   M3 - M2 >= +0.30 dB, one-sided paired 95% lower bound above zero
  noninferior   M3 - best other arm >= -0.20 dB, comparator from the same run

All of these are module constants with no command-line override. They are equally frozen, so
exposing any one as a flag would let a re-run at a different size still call itself a
Protocol 014 run.

`noise_std` is not a `RunConfig` field, so it is injected by binding it into
`experiment.make_example` — the same seam `tests/test_experiment.py` patches. Nothing in
`src` is modified, and the arms are paired by construction because `example_seed` derives
evaluation seeds from `config.seed`, which is identical across arms.

    uv run --frozen python examples/run_protocol014.py --output runs/protocol014
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from gyrorestore import experiment, synthetic
from gyrorestore.experiment import RunConfig, train

NOISE_STD = 0.0005
EVAL_SAMPLES = 400
TRAIN_SAMPLES = 16
SUPERIORITY_MARGIN = 0.30
NONINFERIORITY_MARGIN = -0.20
ARMS = ("none", "diagonal", "structured")


def psnr_series(report):
    """Restored PSNR per evaluation example, in the report's own order."""
    values = [row["restored"]["psnr_db"] for row in report["evaluation"]]
    if any(v is None for v in values):
        raise ValueError("a perfect reconstruction produced psnr_db=None; handle before scoring")
    return np.array(values, dtype=np.float64)


def paired(difference, *, margin, side):
    """Paired t summary with the one-sided bound the protocol's rule needs."""
    n = len(difference)
    mean, sd = float(difference.mean()), float(difference.std(ddof=1))
    se = sd / np.sqrt(n)
    critical = stats.t.ppf(0.95, n - 1)
    lower, upper = mean - critical * se, mean + critical * se
    half_width = float(stats.t.ppf(0.975, n - 1) * se)
    passed = lower > margin if side == "greater" else upper < margin
    return {
        "n": n,
        "mean_db": mean,
        "sd_db": sd,
        "one_sided_95_lower_db": float(lower),
        "half_width_db": half_width,
        "margin_db": margin,
        "passed": bool(passed),
        "resolved": bool(half_width <= abs(margin)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"{args.output} exists; choose a new directory")
    args.output.mkdir(parents=True)

    # Bind the frozen noise level into the example factory both call sites use.
    bound = partial(synthetic.make_example, noise_std=NOISE_STD)
    experiment.make_example = bound

    reports = {}
    for arm in ARMS:
        config = RunConfig(
            uncertainty=arm,
            eval_samples=EVAL_SAMPLES,
            train_samples=TRAIN_SAMPLES,
        )
        print(f"running {arm} ...", flush=True)
        reports[arm] = train(config, args.output / arm)
        series = psnr_series(reports[arm])
        print(f"  {arm:11} mean restored PSNR {series.mean():8.4f} dB over {len(series)}")

    scores = {arm: psnr_series(reports[arm]) for arm in ARMS}
    seeds = {arm: [r["seed"] for r in reports[arm]["evaluation"]] for arm in ARMS}
    if seeds["none"] != seeds["diagonal"] or seeds["none"] != seeds["structured"]:
        raise ValueError("arms are not paired: evaluation seeds differ")

    # Superiority: M3 against the matched diagonal control.
    superiority = paired(
        scores["structured"] - scores["diagonal"], margin=SUPERIORITY_MARGIN, side="greater"
    )

    # Noninferiority: M3 against the best-performing other arm, identified from this run.
    means = {arm: float(scores[arm].mean()) for arm in ARMS}
    best_other = max(("none", "diagonal"), key=lambda a: means[a])
    noninferiority = paired(
        scores["structured"] - scores[best_other],
        margin=NONINFERIORITY_MARGIN,
        side="greater",
    )

    verdict = (
        "hypothesis supported"
        if superiority["passed"] and noninferiority["passed"]
        else "hypothesis not supported"
    )
    unresolved = [
        name
        for name, test in (("superiority", superiority), ("noninferiority", noninferiority))
        if not test["resolved"]
    ]

    summary = {
        "protocol": "014",
        "scope": "re-specified uncertainty comparison at the frozen configuration",
        "noise_std": NOISE_STD,
        "eval_samples": EVAL_SAMPLES,
        "train_samples": TRAIN_SAMPLES,
        "arm_mean_psnr_db": means,
        "best_other_arm": best_other,
        "superiority_M3_minus_M2": superiority,
        "noninferiority_M3_minus_best_other": noninferiority,
        "verdict": verdict,
        "unresolved_tests": unresolved,
        "training_mse_final": {a: reports[a]["training_mse"][-1] for a in ARMS},
    }
    (args.output / "protocol014-summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )

    print("\n=== Protocol 014 result ===")
    for arm in ARMS:
        print(f"  {arm:11} {means[arm]:9.4f} dB")
    print(
        f"\n  superiority   M3-M2 {superiority['mean_db']:+.4f} dB   "
        f"lower {superiority['one_sided_95_lower_db']:+.4f}   "
        f"margin +{SUPERIORITY_MARGIN}   {'PASS' if superiority['passed'] else 'FAIL'}"
    )
    print(
        f"  noninferior   M3-{best_other} {noninferiority['mean_db']:+.4f} dB   "
        f"lower {noninferiority['one_sided_95_lower_db']:+.4f}   "
        f"margin {NONINFERIORITY_MARGIN}   {'PASS' if noninferiority['passed'] else 'FAIL'}"
    )
    print(f"\n  VERDICT: {verdict}")
    if unresolved:
        print(f"  UNRESOLVED (half-width exceeds margin): {', '.join(unresolved)}")
    print(f"\nwrote {args.output / 'protocol014-summary.json'}")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
