"""018 Amendments 6 and 7 analysis, frozen before any output: the trained arm's verdict.

Inputs: the arm's report.json (evals init / two_thirds / end, per-case rows) and the matched
oracle-sigma rows (u018_oracle_sigma.py, same job and device).
  Primary   D = end - init on the 150, paired; bootstrap 95 % CI (10,000 resamples over
            cases, default_rng(0)); share improved.
  Verdict   success: D >= 0.5, CI low > 0 and end - 2/3 > 0 on the 150;
            weak:    0.2 <= D < 0.5 and CI low > 0;
            null:    D < 0.2 or CI low <= 0;
            between: anything else (D >= 0.5 with CI low > 0 but not still rising).
  Secondary per-region D and D SSIM; on the S0(a) cases inside the 150: the learned D and the
            oracle D (oracle - init, both CG 10), each with a CI, and their ratio of means,
            labelled indicative.
"""

import argparse
import json
from pathlib import Path

import numpy as np

RESAMPLES = 10_000


def bootstrap(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(0)
    means = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(1)
    return float(values.mean()), [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]


def verdict(delta, low, rising):
    if delta >= 0.5 and low > 0 and rising:
        return "success"
    if 0.2 <= delta < 0.5 and low > 0:
        return "weak"
    if delta < 0.2 or low <= 0:
        return "null"
    return "between"


def analyse(report, oracle_rows):
    evals = {e["label"]: e for e in report["evals"]}
    init = {r["id"]: r for r in evals["init"]["rows"]}
    end = {r["id"]: r for r in evals["end"]["rows"]}
    mid = {r["id"]: r for r in evals["two_thirds"]["rows"]}
    ids = sorted(end)
    if sorted(init) != ids or sorted(mid) != ids:
        raise ValueError("init, 2/3 and end must cover the same cases")
    gains = [end[c]["psnr"] - init[c]["psnr"] for c in ids]
    delta, ci = bootstrap(gains)
    rising = float(np.mean([end[c]["psnr"] - mid[c]["psnr"] for c in ids]))
    out = {
        "n": len(ids),
        "delta": delta,
        "ci": ci,
        "improved": float(np.mean(np.array(gains) > 0)),
        "end_minus_two_thirds": rising,
        "verdict": verdict(delta, ci[0], rising > 0),
        "ssim": float(np.mean([end[c]["ssim"] - init[c]["ssim"] for c in ids])),
        "regions": {
            k: float(
                np.mean(
                    [
                        end[c][k] - init[c][k]
                        for c in ids
                        if end[c][k] is not None and init[c][k] is not None
                    ]
                )
            )
            for k in ("support", "border", "light")
        },  # fmt: skip
    }
    oracle = {r["id"]: r for r in oracle_rows if not r.get("blind")}
    pairs = sorted(c for c in oracle if c in end)
    if pairs:
        learned = bootstrap([end[c]["psnr"] - init[c]["psnr"] for c in pairs])
        reference = bootstrap([oracle[c]["psnr"] - init[c]["psnr"] for c in pairs])
        out["oracle"] = {
            "n": len(pairs),
            "learned": {"mean": learned[0], "ci": learned[1]},
            "oracle": {"mean": reference[0], "ci": reference[1]},
            # A6 reporting rule (13 Oct, after the 2-case MPS smoke): only when the oracle's CI
            # excludes 0; otherwise the ratio is unstable and reported as not applicable
            "ratio_of_means": learned[0] / reference[0]
            if reference[1][0] > 0 or reference[1][1] < 0
            else "n/a (oracle CI includes 0)",
            "label": "indicative (n small; scalar oracle sigma, CG 10, same init)",
        }
    crit = report.get("criterion") or {}
    out["end_minus_b6"] = crit.get("end_minus_b6")
    out["b6_label"] = "dev, B6-favoured, small n"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("oracle_rows", type=Path, nargs="?", help="A6 only; A7 has none")
    args = parser.parse_args()
    text = args.oracle_rows.read_text() if args.oracle_rows else ""
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    print("A6", json.dumps(analyse(json.loads(args.report.read_text()), rows)), flush=True)


if __name__ == "__main__":
    main()
