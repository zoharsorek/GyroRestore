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
  Decision        select the spacing with the best paired quality. Among candidates
                  whose paired intervals overlap, take the cheapest - the fewest poses.
  Not the floor   the floor measurement narrowed the candidate set and does not decide
                  the winner. This repository's own frozen evidence records floor
                  reduction and restoration quality moving in opposite directions, so
                  selecting on the diagnostic rather than on quality would repeat that
                  mistake deliberately.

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

from gyrorestore.input_audit import LUMA, K
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions

CANDIDATES = (2.0, 3.0, 4.0)
SIGMA, STAGES, CG_STEPS, MULTIPLIER = 0.01, 8, 300, 4.0


def luminance(path):
    return np.array(Image.open(path).convert("RGB"), np.float32) / 255 @ LUMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/GyroBlur-Synth", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=30)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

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
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[name] = {
                "mean": float(d.mean()),
                "ci": [float(d.mean() - half), float(d.mean() + half)],
            }
            line += f"{d.mean():+10.4f}  [{d.mean() - half:+.4f},{d.mean() + half:+.4f}]"
        summary[arm] = out
        print(line)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scope": "spacing selection on development data; rule fixed before the run",
                "rule": "best paired quality; cheapest among overlapping intervals; not the floor",
                "candidates_px": list(CANDIDATES),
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
