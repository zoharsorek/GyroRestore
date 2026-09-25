#!/usr/bin/env python3
"""P1 gate, step 0: camera-IMU axis mapping and coarse timing offset from real frames.

Feature-free version of Karpenko et al. 2011. Consecutive frames are registered by phase
correlation on three tiles of distant content, and each tile's measured shift is compared
with the shift the gyro predicts between the two exposures' time-averaged poses. Axis
mapping must be settled before any timing work, because a wrong axis or sign looks like
a timing offset.

DECISION RULE, fixed here before the first run:

  Candidates   24 proper signed axis permutations M times sign s in {+1, -1} (the body-
               rate convention), times a timing offset t_d on a 5 ms grid over +-150 ms.
               The wide grid covers start/mid/end timestamp-event ambiguity (+-95 ms).
  Pairs        consecutive frames whose tiles are each < 30 % saturated, optionally
               restricted to the frame_number column of a --frames CSV.
  Tiles        per-pixel temporal median over the used frames is subtracted first.

INSTRUMENT CORRECTION, 25 September 2026, before the second run: the first run on
120113 (all frames, no median subtraction) returned INCONCLUSIVE with a measured shift
median of 0.5 px against ~5 px predicted, consistent with fixed sensor dust/hot pixels
pinning phase correlation at zero. The decision rule above is unchanged.

SECOND CORRECTION, same day, before the third run: the median-subtracted runs were
still INCONCLUSIVE with a ~5 px floor. The gyro carries a constant bias of about
(0.0065, -0.0075, 0.0088) rad/s, identical in the static stretches at both ends of
120113, i.e. ~6 px of false motion per 200 ms. Bias is now the mean gyro over the
leading static stretch (first STATIC_S seconds; its per-axis std is reported), subtracted
before integration. Rule unchanged.
  Score        median over pairs and tiles of |measured - predicted| shift, full-res px.
  ACCEPT       all three hold, else INCONCLUSIVE:
               (1) best score <= 10 px;
               (2) best score of any other (M, s) at any t_d >= 2x the best;
               (3) best score under shuffled IMU windows (20 permutations of which pair
                   gets which gyro window) >= 2x the best, in every permutation.
  Timing       reported as the score curve over t_d at the accepted (M, s). It is not
               accepted here; P1(c) decides identifiability from blur.

Nominal intrinsics (f = 8 mm / 3.45 um, principal point at sensor centre) and the host-
anchored clock of Protocol 006 are assumptions; t_d absorbs the host-latency offset.

    uv run --frozen python examples/axis_timing_gate.py --root /path/to/capture \
        --output runs/gate.json
    uv run --frozen python examples/axis_timing_gate.py --selfcheck
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial.transform import Rotation, Slerp
from skimage.registration import phase_cross_correlation

from gyrorestore.data import ClockMap, read_camera, read_yost

FOCAL, SHAPE = 8000 / 3.45, (1200, 1920)
K = np.array([[FOCAL, 0, SHAPE[1] / 2], [0, FOCAL, SHAPE[0] / 2], [0, 0, 1.0]])
TILES = [(680, 480), (680, 960), (680, 1440)]  # (row, col) centres on distant content
HALF, SAT_LIMIT, SAMPLES = 256, 0.30, 15
STATIC_S = 10.0
OFFSETS = np.arange(-0.150, 0.1501, 0.005)


def axis_candidates():
    """The 24 proper signed permutation matrices."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def orientation_track(times, gyro, sign):
    """Body-frame integration, right-multiplied as in geometry.exposure_homographies."""
    steps = Rotation.from_rotvec(sign * (gyro[1:] + gyro[:-1]) / 2 * np.diff(times)[:, None])
    poses = [Rotation.identity()]
    for step in steps:
        poses.append(poses[-1] * step)
    return Slerp(times, Rotation.concatenate(poses))


def predicted_shifts(track, windows, offset, mappings):
    """Time-averaged pixel position of each tile centre, frame j minus frame i.

    windows: pairs x 2 x (start, end) exposure times on the IMU clock.
    Returns mappings x pairs x tiles x (dx, dy).
    """
    q = np.linspace(0, 1, SAMPLES)
    t = windows[..., :1] + (windows[..., 1:] - windows[..., :1]) * q + offset  # P x 2 x S
    r_imu = track(t.ravel()).as_matrix().reshape(*t.shape, 3, 3)
    centres = np.array([[c, rr, 1.0] for rr, c in TILES]) @ np.linalg.inv(K).T
    out = []
    for m in mappings:
        r = m @ r_imu @ m.T  # camera-frame orientation
        rays = np.einsum("pab,tb->pta", r[:, 0, SAMPLES // 2], centres)  # frame i midpoint
        pix = np.einsum("ab,pfscb,ptc->pfsta", K, r, rays)  # K R^T d
        pix = pix[..., :2] / pix[..., 2:]
        mean = pix.mean(axis=2)
        out.append(mean[:, 1] - mean[:, 0])
    return np.stack(out)


def scores(measured, predicted):
    """Median |error| over pairs and tiles; predicted may carry leading axes."""
    return np.median(np.linalg.norm(measured - predicted, axis=-1), axis=(-2, -1))


def search(tracks, windows):
    """Predictions for every (sign, mapping, offset): 2 x 24 x offsets x P x T x 2."""
    mappings = axis_candidates()
    return np.stack(
        [
            np.stack([predicted_shifts(tracks[s], windows, o, mappings) for o in OFFSETS], 1)
            for s in (1, -1)
        ]
    )


def decide(grid):
    """grid: 2 x 24 x offsets scores. Returns best (sign index, mapping, offset index)."""
    best_idx = np.unravel_index(np.argmin(grid), grid.shape)
    per_candidate = grid.min(axis=2)
    best = float(per_candidate[best_idx[:2]])
    others = per_candidate.copy()
    others[best_idx[:2]] = np.inf
    return best_idx, best, float(others.min())


def tile(image, row, col):
    return image[row - HALF : row + HALF : 2, col - HALF : col + HALF : 2]


def measure(root, frames=None):
    """Load frames, return windows, measured tile shifts (full-res px) and kept frame ids."""
    camera, imu = read_camera(root / "camera_timestamps.csv"), read_yost(root / "imu_yost.csv")
    first_host = int((root / "camera_timestamps.csv").read_text().splitlines()[1].split(",")[1])
    clock = ClockMap(camera[0].hardware_ns, (first_host - int(imu.host_ns[0])) * 1e-9, 1e-9)
    times = ClockMap(int(imu.ticks[0]), 0.0, 1e-6)(imu.ticks)
    window = np.hanning(HALF)[:, None] * np.hanning(HALF)[None]
    tiles, spans = {}, {}
    for frame in camera:
        path = root / f"frame_{frame.frame_id:06d}.tiff"
        if not path.exists() or (frames is not None and frame.frame_id not in frames):
            continue
        image = tifffile.imread(path).astype(np.float32) / 65535
        cut = [tile(image, r, c) for r, c in TILES]
        if max((t > 0.98).mean() for t in cut) < SAT_LIMIT:
            tiles[frame.frame_id] = cut
        spans[frame.frame_id] = frame.interval(clock, timestamp_event="start")
    fixed = [np.median([tiles[f][n] for f in tiles], axis=0) for n in range(len(TILES))]
    for f, cut in tiles.items():
        tiles[f] = [((t - p) - (t - p).mean()) * window for t, p in zip(cut, fixed, strict=True)]
    pairs = [(i, i + 1) for i in sorted(tiles) if i + 1 in tiles]
    measured = np.array(
        [
            [
                -phase_cross_correlation(a, b, upsample_factor=4, normalization=None)[0][::-1] * 2
                for a, b in zip(tiles[i], tiles[j], strict=True)
            ]
            for i, j in pairs
        ]
    )  # content displacement i -> j as (dx, dy)
    windows = np.array([[spans[i], spans[j]] for i, j in pairs])
    static = times < times[0] + STATIC_S
    bias = imu.gyro[static].mean(axis=0)
    spread = imu.gyro[static].std(axis=0)
    return times, imu.gyro - bias, windows, measured, pairs, (bias, spread)


def run(root, output, *, frames=None, seed=120113):
    times, gyro, windows, measured, pairs, (bias, spread) = measure(Path(root), frames)
    tracks = {s: orientation_track(times, gyro, s) for s in (1, -1)}
    predicted = search(tracks, windows)
    grid = scores(measured, predicted)
    best_idx, best, runner = decide(grid)
    rng = np.random.default_rng(seed)
    control = [
        float(scores(measured, predicted[:, :, :, rng.permutation(len(pairs))]).min())
        for _ in range(20)
    ]
    checks = {
        "best_le_10px": best <= 10,
        "runner_up_ge_2x": runner >= 2 * best,
        "shuffled_ge_2x": all(c >= 2 * best for c in control),
    }
    candidates, signs = axis_candidates(), (1, -1)
    per_candidate = grid.min(axis=2)
    order = np.argsort(per_candidate, axis=None)[:5]
    report = {
        "scope": "P1 step 0 axis/timing gate; nominal intrinsics, host-anchored clock",
        "capture": Path(root).name,
        "pairs": len(pairs),
        "frame_filter": None if frames is None else sorted(frames),
        "gyro_bias_rad_s": bias.tolist(),
        "static_std_rad_s": spread.tolist(),
        "verdict": "ACCEPT" if all(checks.values()) else "INCONCLUSIVE",
        "checks": checks,
        "best": {
            "camera_from_imu": candidates[best_idx[1]].tolist(),
            "rate_sign": signs[best_idx[0]],
            "score_px": best,
            "offset_ms": float(OFFSETS[best_idx[2]] * 1000),
        },
        "runner_up_score_px": runner,
        "shuffled_best_scores_px": control,
        "top5": [
            {
                "camera_from_imu": candidates[j].tolist(),
                "rate_sign": signs[i],
                "score_px": float(per_candidate[i, j]),
            }
            for i, j in (np.unravel_index(k, per_candidate.shape) for k in order)
        ],
        "offset_curve_ms_px": [
            [float(o * 1000), float(v)]
            for o, v in zip(OFFSETS, grid[best_idx[0], best_idx[1]], strict=True)
        ],
        "measured_shift_median_px": float(np.median(np.linalg.norm(measured, axis=-1))),
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


def selfcheck():
    """Phase-correlation sign, and recovery of a planted (M, s, t_d) through the search."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal((HALF, HALF))
    moved = np.roll(base, (3, -5), axis=(0, 1))  # content moves down 3, left 5
    shift = -phase_cross_correlation(base, moved, normalization=None)[0][::-1]
    assert np.allclose(shift, (-5, 3)), shift

    times = np.arange(0, 20, 1 / 500)
    gyro = np.stack([np.sin(1.3 * times), np.cos(0.7 * times), 0.5 * np.sin(2.1 * times)], 1)
    starts = np.arange(1, 19, 0.2)
    windows = np.stack(
        [np.stack([starts, starts + 0.19], 1)[:-1], np.stack([starts, starts + 0.19], 1)[1:]], 1
    )
    tracks = {s: orientation_track(times, gyro, s) for s in (1, -1)}
    true_offset = OFFSETS[40]
    measured = predicted_shifts(tracks[-1], windows, true_offset, [axis_candidates()[7]])[0]
    measured = measured + rng.normal(0, 0.5, measured.shape)
    best_idx, best, runner = decide(scores(measured, search(tracks, windows)))
    assert tuple(int(i) for i in best_idx) == (1, 7, 40) and runner > 2 * best, (
        best_idx,
        best,
        runner,
    )
    print("selfcheck passed: sign convention and planted mapping/offset recovered")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root")
    parser.add_argument("--output")
    parser.add_argument("--frames", help="CSV whose frame_number column selects frames")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    else:
        chosen = None
        if args.frames:
            with open(args.frames, newline="") as stream:
                chosen = {int(r["frame_number"]) for r in csv.DictReader(stream)}
        print(json.dumps(run(args.root, args.output, frames=chosen), indent=2))
