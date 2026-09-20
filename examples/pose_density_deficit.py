#!/usr/bin/env python3
"""Does denser pose sampling fit the data better while scoring worse?

Protocol 013 recorded an anomaly in its temporal arm: 33-pose inference beat 129-pose
even though 129 matched the observation renderer exactly. Saturation explains why 129
gained nothing. It does not explain a deficit.

013 cannot settle it. Its `forward_rmse` is the floor - what the *true* image achieves
under each operator - not the residual the restoration actually reached, and predictions
were discarded. This measures the missing number on more cases, and reports both metrics
so a replication that recovers one and not the other cannot be read as recovering both.

Each arm is scored under H_129, the operator that generated the observation, on the mask
common to both arms. Scoring each arm under its own operator answers a different question
- whether a solution satisfies its own model - and cannot compare the two.

SELECTION RULE: the first `--cases` training ids in ascending order carrying both sharp
and avg_blur. Fixed here rather than chosen per run, because with a direction this
marginal, case selection is the remaining lever.

Settings replicate 013's temporal arm: observation rendered at 129 poses by the package's
independent SciPy renderer, eight stages, sigma .01, cap300, fixed IRCNN at multiplier 1 --
not the 4 the project's frozen runs and `select_spacing.py` use, so scores here do not
compare row for row with that script's.
Training split only - Protocol 008 bars parameter search on test.

    uv run --frozen python examples/pose_density_deficit.py --checkpoint ircnn_gray.pth
    uv run --frozen python examples/pose_density_deficit.py --selfcheck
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
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate, resample
from gyrorestore.natural_feasibility import render
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions

SIGMA, STAGES, CG_STEPS, NOISE = 0.01, 8, 300, 0.01
SPARSE, DENSE = 33, 129
# 013 ran at multiplier 1, so replication does too. `select_spacing.py` uses 4, the
# project's frozen setting: its results are not comparable with these row for row.
MULTIPLIER = 1
# Every module whose code decides a number in the report, this script included. Without
# it the output cannot say which version of the selection rule produced it, and the
# rule living in the repository rather than in correspondence is this script's point.
SOURCES = (
    "natural_feasibility.py",
    "motion_field.py",
    "operator.py",
    "penalty.py",
    "pnp.py",
    "spatial_profile.py",
    "ircnn.py",
    "input_audit.py",
)


def source_hashes():
    package = Path(gyrorestore.__file__).parent
    hashes = {name: sha256(package / name) for name in SOURCES}
    hashes[Path(__file__).name] = sha256(Path(__file__))
    return hashes


def trapezoid(count):
    """Exposure weights: half at the endpoints, as every operator in the package uses."""
    weights = np.ones(count)
    weights[[0, -1]] = 0.5
    return weights / weights.sum()


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def build(points, count, shape):
    poses = resample(points, count, K)
    return MotionBlur(
        torch.from_numpy(np.linalg.inv(poses)).float(),
        torch.from_numpy(trapezoid(count)).float(),
        shape,
    )


def summarise(records):
    """Direction and spread for both metrics; the residual gap is signed toward DENSE."""
    summary = {}
    for key, label in (("gap", "residual_gap"), ("d_ssim", "ssim"), ("d_psnr", "psnr")):
        values = np.array([record[key] for record in records])
        positive = int((values > 0).sum())
        summary[label] = {
            "positive": positive,
            "n": len(values),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "sign_test_p": float(stats.binomtest(positive, len(values), 0.5, "greater").pvalue),
        }
    return summary


def report(summary):
    gap = summary["residual_gap"]
    print(
        f"\nresidual gap positive (x_{DENSE} fits the data better) in "
        f"{gap['positive']}/{gap['n']}   sign test p={gap['sign_test_p']:.4f}"
    )
    print(
        f"mean gap {gap['mean']:+.6f} ({gap['mean'] / NOISE * 100:+.2f}% of the noise floor)"
        + (f", sd {gap['sd']:.6f}" if gap["sd"] is not None else "")
    )
    for metric in ("ssim", "psnr"):
        entry = summary[metric]
        unit = " dB" if metric == "psnr" else ""
        print(
            f"{metric.upper():5} favours x_{SPARSE} in {entry['positive']}/{entry['n']}"
            f"   sign test p={entry['sign_test_p']:.4f}"
            f"   mean {entry['mean']:+.4f}{unit}"
            + (f", sd {entry['sd']:.4f}" if entry["sd"] is not None else "")
        )


def selfcheck():
    """The summary must read each metric's own direction, not inherit one from another."""
    records = [
        {"gap": +1e-4, "d_ssim": +0.02, "d_psnr": -0.1},
        {"gap": +2e-4, "d_ssim": +0.03, "d_psnr": +0.1},
        {"gap": -1e-4, "d_ssim": +0.01, "d_psnr": -0.2},
    ]
    summary = summarise(records)
    assert summary["residual_gap"]["positive"] == 2, summary
    assert summary["ssim"]["positive"] == 3, summary
    assert summary["psnr"]["positive"] == 1, summary
    assert summary["ssim"]["n"] == 3
    # A unanimous three-case direction is p=0.125 one-sided: the strongest three can give.
    assert abs(summary["ssim"]["sign_test_p"] - 0.125) < 1e-12, summary
    assert abs(summary["residual_gap"]["mean"] - 2e-4 / 3) < 1e-12, summary
    report(summary)
    print("\nselfcheck passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="ircnn_gray.pth")
    parser.add_argument("--cases", type=int, default=12, help="first N training ids, ascending")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--predictions", type=Path, help="directory to keep every restoration")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --selfcheck")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sharp_dir, blur_dir = args.root / "train/sharp", args.root / "train/avg_blur"
    ids = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())
    ids = ids[: args.cases]
    print(f"device {device}   cases: {', '.join(ids)}", flush=True)

    starts = [
        int(t)
        for t in (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])
    if args.predictions:
        args.predictions.mkdir(parents=True, exist_ok=True)

    records = []
    header = ("case", f"r(x{SPARSE})", f"r(x{DENSE})", "gap", "%floor", "dSSIM", "dPSNR")
    print("\n{:9}{:>11}{:>11}{:>11}{:>9}{:>9}{:>9}".format(*header), flush=True)
    for case in ids:
        sharp = luminance(sharp_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
        points = field.point_homographies

        true_operator = build(points, DENSE, sharp.shape)
        dense_poses = true_operator.homographies.double().numpy()
        observed = render(sharp, dense_poses, true_operator.weights.double().numpy())
        observed += np.random.default_rng(13000 + int(case)).normal(0, NOISE, sharp.shape)
        y = torch.from_numpy(observed.astype(np.float32))[None].to(device)

        predictions, masks = {}, {}
        for count in (SPARSE, DENSE):
            built = build(points, count, sharp.shape)
            masks[count] = built.mask.numpy()
            operator = MotionBlur(
                built.homographies.to(device),
                built.weights.to(device),
                built.shape,
                mask=built.mask.to(device),
            )
            model = PenaltyHQS(
                load_stages(args.checkpoint, schedule(SIGMA, STAGES)[1], device=device),
                noise_sigma=SIGMA,
                cg_steps=CG_STEPS,
            ).to(device)
            with torch.no_grad():
                prediction, _ = model(y, operator, multiplier=MULTIPLIER, diagnostics=True)
            predictions[count] = prediction.cpu().numpy()[0]
            if args.predictions:
                np.save(args.predictions / f"{case}-{count}.npy", predictions[count])

        common = masks[SPARSE] & masks[DENSE]
        residual, score = {}, {}
        for count in (SPARSE, DENSE):
            with torch.no_grad():
                reblurred = true_operator.forward(
                    torch.from_numpy(predictions[count])[None]
                ).numpy()[0]
            residual[count] = float(np.sqrt(np.mean(((reblurred - observed)[common]) ** 2)))
            score[count] = regions(predictions[count], sharp, common)["full"]

        gap = residual[SPARSE] - residual[DENSE]
        record = {
            "case": case,
            "common_mask_fraction": float(common.mean()),
            f"residual_{SPARSE}": residual[SPARSE],
            f"residual_{DENSE}": residual[DENSE],
            "gap": gap,
            f"ssim_{SPARSE}": score[SPARSE]["ssim"],
            f"ssim_{DENSE}": score[DENSE]["ssim"],
            "d_ssim": score[SPARSE]["ssim"] - score[DENSE]["ssim"],
            f"psnr_db_{SPARSE}": score[SPARSE]["psnr_db"],
            f"psnr_db_{DENSE}": score[DENSE]["psnr_db"],
            "d_psnr": score[SPARSE]["psnr_db"] - score[DENSE]["psnr_db"],
        }
        records.append(record)
        print(
            f"{case:9}{residual[SPARSE]:11.6f}{residual[DENSE]:11.6f}{gap:+11.6f}"
            f"{gap / NOISE * 100:+8.2f}%{record['d_ssim']:+9.4f}{record['d_psnr']:+9.3f}",
            flush=True,
        )

    summary = summarise(records)
    report(summary)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "scope": "training-split diagnosis of Protocol 013's temporal anomaly",
                    "selection_rule": (
                        f"first {args.cases} training ids ascending carrying sharp and avg_blur"
                    ),
                    "settings": {
                        "sigma": SIGMA,
                        "stages": STAGES,
                        "cg_steps": CG_STEPS,
                        "noise_std": NOISE,
                        "observation_poses": DENSE,
                        "multiplier": MULTIPLIER,
                        "scored_under": f"H_{DENSE}",
                    },
                    "device": device,
                    "source_hashes": source_hashes(),
                    "provenance": provenance(__file__),
                    "rows": records,
                    "summary": summary,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("\nwrote", args.output)


if __name__ == "__main__":
    main()
