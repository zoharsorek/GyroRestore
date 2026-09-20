#!/usr/bin/env python3
"""Select the operator's sampling spacing on development data.

This is parameter selection, not a hypothesis test. The spacing is a property of the
forward operator rather than a claim anyone publishes: nobody will write "3.0 px/sample
beats nine poses". The claim is downstream, and it will be tested with whatever operator
is frozen. Protocol 002 already governs selection on development data, so what is needed
is that the rule is fixed before the run and the chosen value recorded before the
primary-hypothesis comparison - from that point the spacing is part of the method under
test. This file IS that record; its commit precedes its first run.

SELECTION RULE, fixed here in advance:

  Candidates      2.0, 3.0 and 4.0 px per sample, against the nine-pose incumbent.
  Data            training cases only, the first N ids in ascending order with both
                  sharp and avg_blur on disk.
  Criterion       mean paired PSNR and SSIM against the sharp reference, both computed
                  on the mask common to every arm so the cells are comparable.
  Eligibility     a candidate is disqualified if its paired PSNR interval lies entirely
                  below zero - a demonstrated loss disqualifies regardless of SSIM.
  Deciding metric SSIM, among eligible candidates. SSIM carries the weight for this line
                  of work because the defect being corrected is structural and PSNR
                  concealed it; PSNR is retained as the disqualifying guard above rather
                  than as a second criterion needing a tie-break.
  Indistinguishable  two candidates are indistinguishable if their SSIM paired-difference
                  intervals overlap EACH OTHER. Among indistinguishable winners, take the
                  cheapest - the fewest mean poses.
  Decline         if no eligible candidate's SSIM interval lies entirely above zero, the
                  selection is the nine-pose incumbent and the run reports no change.
                  Stated explicitly because it is the outcome that leaves the work
                  unrewarded and is therefore the one most likely to be talked around.

  Not the floor   the floor measurement narrowed the candidate set and does not decide
                  the winner. This repository's own frozen evidence records floor
                  reduction and restoration quality moving in opposite directions, so
                  selecting on the diagnostic rather than on quality would repeat that
                  mistake deliberately.

The decision is COMPUTED by decide(), not described. An earlier version recorded the rule
as prose and printed a table for a human to apply it to, which left the deciding metric,
the meaning of overlap, what overlap is measured against, and the decline case all to be
resolved with the numbers already visible. Four such choices is not a rule. The persisted
JSON carries the selected arm, the reason, and a rule string rendered from the constants
decide() uses, so the artifact cannot describe a rule other than the one that ran.

No sample-size calculation, deliberately. A selection has no margin, so there is nothing
to be underpowered against, and no variance is inherited from another configuration -
which is the trap Protocol 014's sizing fell into. Run enough cases that the ranking is
stable, report every paired difference with its interval, and pick.

Separately recorded as a stated assumption, because it is NOT part of this selection:
resampling a released camera motion field treats its nine published positions as samples
of a continuous path rather than as the motion itself. Protocol 013 defines the Slerp
construction and is careful to call it a defined synthetic ground truth rather than a
recovered trajectory. Applying it to released benchmark data makes the stronger claim
that the authors rendered at higher density and Slerp approximates what they did. The
evidence for that is the floor dropping when the field is resampled, which would not
happen if nine were the truth. That assumption is separable from the spacing value and
is the one to revisit if the benchmark path is ever challenged.

    uv run --frozen python examples/select_spacing.py --checkpoint /path/to/ircnn_gray.pth \
        --cases 30 --output runs/spacing-selection.json
"""

import argparse
import json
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

CANDIDATES = (2.0, 3.0, 4.0)
DECIDING_METRIC = "ssim"
# 4 is the project's frozen data-fidelity setting. `pose_density_deficit.py` uses 1,
# replicating Protocol 013: its scores are not comparable with these row for row.
SIGMA, STAGES, CG_STEPS, MULTIPLIER = 0.01, 8, 300, 4.0
# Every module whose code decides a number in the report, this script included. The
# rule being committed before the run is this script's whole argument, and without
# the hash the output cannot show which version of the rule produced it.
SOURCES = (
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


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def interval(differences, confidence=0.95):
    """Paired mean and t-interval over the same cases."""
    half = (
        stats.t.ppf(0.5 + confidence / 2, len(differences) - 1)
        * differences.std(ddof=1)
        / np.sqrt(len(differences))
    )
    return {
        "mean": float(differences.mean()),
        "ci": [float(differences.mean() - half), float(differences.mean() + half)],
    }


def describe_rule():
    """Render the rule from the constants decide() uses, so it cannot drift from the code.

    An earlier version persisted a hand-written sentence describing a superseded rule.
    A reader reconstructing the decision from that artifact would have applied the wrong
    rule to the right table and could have reached a different answer, with nothing in
    the file revealing the discrepancy.
    """
    return (
        f"candidates {list(CANDIDATES)} px/sample against the nine-pose incumbent; "
        "a candidate is disqualified if its paired PSNR interval lies entirely below "
        f"zero; among the eligible, {DECIDING_METRIC} decides and must have its interval "
        f"entirely above zero; the best {DECIDING_METRIC} arm is then compared with each "
        "other arm PAIRWISE on the same cases, and an arm counts as unresolved against it "
        "only if that paired interval contains zero; the fewest mean poses among the "
        "unresolved set wins; if no eligible candidate qualifies, the nine-pose incumbent "
        "is selected unchanged"
    )


def selfcheck():
    """Drive every branch of decide() on synthetic summaries.

    decide() is pure and needs no data, so the reason examples/ sits outside the
    per-module test invariant - that Drive scraping cannot be meaningfully tested -
    does not apply to it. The decline branch matters most: it fires only when the work
    is unrewarded, so it is the least likely to be exercised by accident and the most
    likely to be argued with when it fires.
    """

    def arm(psnr, ssim, poses, versus=None):
        return {
            "mean_poses": poses,
            "psnr": {"mean": sum(psnr) / 2, "ci": list(psnr)},
            DECIDING_METRIC: {"mean": sum(ssim) / 2, "ci": list(ssim)},
            "versus": {
                other: {"mean": sum(ci) / 2, "ci": list(ci)} for other, ci in (versus or {}).items()
            },
        }

    winner, reason = decide({"2.0px": arm((-0.1, 0.1), (-0.01, 0.01), 30)})
    assert winner == "nine" and "incumbent stands" in reason, reason

    winner, _ = decide({"2.0px": arm((-0.5, -0.2), (0.01, 0.03), 30)})
    assert winner == "nine", "a demonstrated PSNR loss must disqualify regardless of SSIM"

    winner, _ = decide(
        {
            "2.0px": arm((0.1, 0.3), (0.010, 0.020), 30, {"3.0px": (0.005, 0.011)}),
            "3.0px": arm((0.0, 0.2), (0.001, 0.004), 20, {"2.0px": (-0.011, -0.005)}),
        }
    )
    assert winner == "2.0px", "a clearly better SSIM must win even when it costs more poses"

    winner, _ = decide(
        {
            "2.0px": arm((0.1, 0.3), (0.010, 0.030), 30, {"3.0px": (-0.002, 0.003)}),
            "3.0px": arm((0.1, 0.3), (0.009, 0.029), 20, {"2.0px": (-0.003, 0.002)}),
        }
    )
    assert winner == "3.0px", "an unresolved paired difference must resolve to the fewest poses"

    # Regression for the defect this rule was amended to remove. Both arms carry wide,
    # heavily overlapping intervals against the COMMON incumbent, while their paired
    # difference is small, precise and clear of zero. The superseded test read the
    # overlap and called them indistinguishable, handing the selection to the cheaper
    # arm; the paired test sees that they separate. These are the real 30-case numbers.
    winner, reason = decide(
        {
            "2.0px": arm((0.38, 0.84), (0.0470, 0.0678), 32.2, {"4.0px": (0.00335, 0.00707)}),
            "4.0px": arm((0.36, 0.75), (0.0424, 0.0619), 16.9, {"2.0px": (-0.00707, -0.00335)}),
        }
    )
    assert winner == "2.0px", (
        "arms whose vs-incumbent intervals overlap must not be called unresolved when "
        f"their paired difference excludes zero; got {winner}: {reason}"
    )
    assert "none" in reason, reason

    print(
        "selfcheck OK: decline, PSNR disqualification, clear winner, "
        "unresolved-to-cheapest, and overlap-is-not-indistinguishability"
    )


def decide(summary):
    """Apply the frozen rule to the paired summaries and return the selected arm.

    Executed rather than interpreted: every branch below was fixed before any number
    existed, so the table cannot influence which branch is taken.
    """
    eligible = {a: v for a, v in summary.items() if v["psnr"]["ci"][1] > 0}
    disqualified = sorted(set(summary) - set(eligible))
    improving = {a: v for a, v in eligible.items() if v[DECIDING_METRIC]["ci"][0] > 0}
    if not improving:
        return "nine", (
            "no eligible candidate improves "
            f"{DECIDING_METRIC} with its interval entirely above zero"
            + (
                f"; disqualified on a demonstrated PSNR loss: {', '.join(disqualified)}"
                if disqualified
                else ""
            )
            + ". The incumbent stands."
        )
    best = max(improving, key=lambda a: improving[a][DECIDING_METRIC]["mean"])

    def unresolved(other):
        """The paired difference between `best` and `other` fails to exclude zero."""
        low, high = improving[best]["versus"][other]["ci"]
        return low <= 0 <= high

    tied = [best] + [a for a in improving if a != best and unresolved(a)]
    winner = min(tied, key=lambda a: improving[a]["mean_poses"])
    return winner, (
        f"best {DECIDING_METRIC} is {best}; not resolved against it, paired: "
        f"{', '.join(sorted(a for a in tied if a != best)) or 'none'}; cheapest of the "
        f"unresolved set is {winner} at {improving[winner]['mean_poses']:.1f} mean poses"
        + (
            f"; disqualified on a demonstrated PSNR loss: {', '.join(disqualified)}"
            if disqualified
            else ""
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cases", type=int, default=30)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selfcheck", action="store_true", help="exercise decide() and exit")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if args.output is None or args.checkpoint is None:
        parser.error("--checkpoint and --output are required unless --selfcheck is given")

    # Captured before any compute, not at write time: a file edited while the run is in
    # flight would otherwise be hashed in its edited state and the report would name code
    # that never ran. That is not hypothetical -- select_spacing.py was edited mid-run
    # earlier, harmlessly, and would have recorded the wrong hash had it carried this then.
    recorded_sources, recorded_provenance = source_hashes(), provenance(__file__)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    root = args.root
    starts = [
        int(t) for t in (root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (root / "gyro_train.txt").read_text().splitlines()]
    times = np.array([int(r[0]) for r in rows], np.int64)
    rates = np.array([[float(v) for v in r[1:]] for r in rows])

    sharp_dir, blur_dir = root / "train/sharp", root / "train/avg_blur"
    ids = sorted(p.stem for p in sharp_dir.glob("*.png") if (blur_dir / p.name).exists())
    ids = ids[: args.cases]
    print(f"{len(ids)} cases, arms: nine-pose incumbent + {CANDIDATES} px/sample", flush=True)

    arms = ["nine", *[f"{c}px" for c in CANDIDATES]]
    records = []
    for index, case in enumerate(ids, 1):
        sharp = luminance(sharp_dir / f"{case}.png")
        blur = luminance(blur_dir / f"{case}.png")
        start = starts[int(case) - 1]
        field = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)

        built = {"nine": field.operator()}
        counts = {"nine": 9}
        for spacing in CANDIDATES:
            built[f"{spacing}px"] = field.operator(spacing=spacing, intrinsics=K)
            counts[f"{spacing}px"] = field.pose_count(spacing)
        common = torch.stack([built[a].mask for a in arms]).all(0)
        numpy_common = common.numpy()

        observed = torch.from_numpy(blur)[None].to(device)
        entry = {"case": case, "path_length_px": field.path_length(), "poses": counts}
        started = time.perf_counter()
        for arm in arms:
            source = built[arm]
            operator = MotionBlur(
                source.homographies.to(device),
                source.weights.to(device),
                source.shape,
                mask=common.to(device),
            )
            model = PenaltyHQS(
                load_stages(args.checkpoint, schedule(SIGMA, STAGES)[1], device=device),
                noise_sigma=SIGMA,
                cg_steps=CG_STEPS,
            ).to(device)
            with torch.no_grad():
                prediction, _ = model(observed, operator, multiplier=MULTIPLIER, diagnostics=True)
            score = regions(prediction.cpu().numpy()[0], sharp, numpy_common)["full"]
            entry[arm] = {"psnr_db": score["psnr_db"], "ssim": score["ssim"]}
        records.append(entry)
        print(
            f"  {index:>3}/{len(ids)} {case}  len {field.path_length():5.1f}px  "
            + "  ".join(
                f"{a}({counts[a]}) {entry[a]['psnr_db']:.2f}/{entry[a]['ssim']:.4f}" for a in arms
            )
            + f"   {time.perf_counter() - started:.0f}s",
            flush=True,
        )

    print("\n=== paired differences against the nine-pose incumbent ===")
    print(f"{'arm':>8}{'mean poses':>12}{'dPSNR':>10}{'95% CI':>20}{'dSSIM':>10}{'95% CI':>20}")
    summary = {}
    for arm in arms[1:]:
        dp = np.array([r[arm]["psnr_db"] - r["nine"]["psnr_db"] for r in records])
        ds = np.array([r[arm]["ssim"] - r["nine"]["ssim"] for r in records])
        mean_poses = float(np.mean([r["poses"][arm] for r in records]))
        out = {"mean_poses": mean_poses}
        line = f"{arm:>8}{mean_poses:12.1f}"
        for name, d in (("psnr", dp), ("ssim", ds)):
            out[name] = interval(d)
            low, high = out[name]["ci"]
            line += f"{d.mean():+10.4f}  [{low:+.4f},{high:+.4f}]"
        # Arm against arm, paired on the same cases. The vs-incumbent intervals above
        # cannot answer this: both carry the full case-to-case variation in how much any
        # density helps, so they are wide and almost perfectly correlated, and their
        # difference is small and precise where each is large and noisy.
        out["versus"] = {
            other: interval(
                np.array([r[arm][DECIDING_METRIC] - r[other][DECIDING_METRIC] for r in records])
            )
            for other in arms[1:]
            if other != arm
        }
        summary[arm] = out
        print(line)

    print(f"\n=== arm against arm, paired on the same cases ({DECIDING_METRIC}) ===")
    for arm in arms[1:]:
        for other, entry in summary[arm]["versus"].items():
            if arm < other:
                low, high = entry["ci"]
                print(
                    f"  {arm} - {other}   {entry['mean']:+.5f}  [{low:+.5f},{high:+.5f}]"
                    f"   {'separates' if low > 0 or high < 0 else 'not resolved'}"
                )

    winner, reason = decide(summary)
    print(f"\nSELECTED: {winner}")
    print(f"  {reason}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scope": "spacing selection on development data; rule fixed before the run",
                "rule": describe_rule(),
                "source_hashes": recorded_sources,
                "provenance": recorded_provenance,
                "selected": winner,
                "selection_reason": reason,
                "deciding_metric": DECIDING_METRIC,
                "candidates_px": list(CANDIDATES),
                "candidates_compared": len(CANDIDATES),
                "multiplicity": (
                    "three candidates against one incumbent; no correction applied, since "
                    "this is a selection rather than a family of confirmatory claims. "
                    "Recorded so a reader sees it was a pick among three rather than a "
                    "single tested contrast."
                ),
                "cases": len(records),
                "summary": summary,
                "rows": records,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
