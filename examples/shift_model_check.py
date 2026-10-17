#!/usr/bin/env python3
"""019 §10 (a): is B6's released S test field "clean gyro + Eq.3 noise + rotation-centre shift"?

PROTOCOL (thesis_auditor, 17 Oct; local, inputs only: no test image or GT is read; nothing is
tuned per case; summary statistics only):
  Cases     200 S test ids, random.Random("shift-model").sample of the 640.
  Released  test/camera_motion_field/<id>.npy decoded to its 9 point homographies P_k
            (projective fit, 0.001 px tolerance, as the earlier cmf audit).
  Clean     motion_field.generate (B6's own generator) on gyro_test.txt samples s..s+10:
            its point homographies Q_k = K R_k K^-1, rotations R_k.
  Model     P_k = T_d K R~_k K^-1 T_-d, R~_k a rotation (from the noisy gyro). Given d, the
            matrix M_k(d) = K^-1 T_-d P_k T_d K must be a rotation up to scale; d is fitted per
            case by least squares on ||M^T M / det(M)^(2/3) - I|| over the 8 non-midpoint poses
            (scipy least_squares, starts d = 0 and the 4 corners of +-400).
  Noise     residual angle(R~_k(d) R_k^T) per pose, the median over poses per case. The
            Eq.3-only prediction: the same quantity between generate(clean) and
            generate(clean + n), n ~ N(mean, std) per axis and per sample (the supplement's
            values), default_rng(case), with d = 0.
  Rule      "shift model confirmed" iff (i) on each axis >= 90 % of fitted d lie in
            [-550, 550] and the KS distance of the fitted d to U[-500, 500] is <= 0.15, AND
            (ii) the median per-case residual is <= 2x the median Eq.3-only prediction.
            Otherwise the S-fair corruption and the recipe need a different model.

    uv run python examples/shift_model_check.py [--cases 200]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).parent))
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.motion_field import generate  # noqa: E402

ROOT, SHAPE = Path("data/GyroBlur-Synth"), (720, 1280)
EQ3_MEAN = np.array([-0.00005643153, -0.00006369004, 0.00021379517])
EQ3_STD = np.array([0.0008631607, 0.0015023947, 0.0007655643])


def decode(vectors, tolerance=0.001):
    """Released field -> 9 point homographies (the earlier cmf_operator.decode, verbatim maths)."""
    field = np.asarray(vectors, dtype=np.float64)
    h, w = field.shape[:2]
    y, x = np.mgrid[:h, :w] * 2
    source = np.stack((x, y, np.ones_like(x)), -1).reshape(-1, 3).astype(np.float64)
    offsets = np.concatenate((np.zeros((h * w, 1, 2)), field.reshape(h * w, 8, 2).cumsum(1)), 1)
    offsets -= offsets[:, 4:5].copy()
    scale = np.array([[1 / w, 0, -1], [0, 1 / h, -1], [0, 0, 1]])
    points = source @ scale.T
    iy = np.unique(np.linspace(0, h - 1, min(h, 12)).astype(int))
    ix = np.unique(np.linspace(0, w - 1, min(w, 20)).astype(int))
    selected = (iy[:, None] * w + ix).ravel()
    a, b = points[selected, :2].T
    poses = []
    for index in range(9):
        target = source.copy()
        target[:, :2] += offsets[:, index]
        u, v = (target @ scale.T)[selected, :2].T
        zero, one = np.zeros_like(a), np.ones_like(a)
        matrix = np.concatenate(
            (
                np.stack((a, b, one, zero, zero, zero, -u * a, -u * b), 1),
                np.stack((zero, zero, zero, a, b, one, -v * a, -v * b), 1),
            )
        )
        solution = np.linalg.lstsq(matrix, np.concatenate((u, v)), rcond=None)[0]
        pose = np.linalg.inv(scale) @ np.append(solution, 1).reshape(3, 3) @ scale
        projected = source @ pose.T
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:] - target[:, :2], axis=1)
        if error.max() > tolerance:
            raise ValueError("field fails the projective tolerance")
        poses.append(pose / pose[2, 2])
    return np.stack(poses)


def translate(d):
    return np.array([[1, 0, d[0]], [0, 1, d[1]], [0, 0, 1.0]])


def unshift(p, d, k):
    return np.linalg.inv(k) @ translate(-np.asarray(d)) @ p @ translate(d) @ k


def rotation_defect(d, poses, k):
    out = []
    for p in np.delete(poses, 4, 0):
        m = unshift(p, d, k)
        m = m / np.cbrt(np.linalg.det(m))
        out.append((m.T @ m - np.eye(3)).ravel())
    return np.concatenate(out)


def fit_shift(poses, k):
    best = None
    for start in ([0, 0], [400, 400], [400, -400], [-400, 400], [-400, -400]):
        r = least_squares(rotation_defect, start, args=(poses, k), x_scale=100.0)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def angle(a, b):
    c = (np.trace(a @ b.T) - 1) / 2
    return float(np.arccos(np.clip(c, -1, 1)))


def rotations(poses, k, d=(0.0, 0.0)):
    out = []
    for p in poses:
        m = unshift(p, d, k)
        u, _, vt = np.linalg.svd(m / np.cbrt(np.linalg.det(m)))
        out.append(u @ vt)
    return out


def residual(poses_a, d, poses_b, k):
    ra, rb = rotations(poses_a, k, d), rotations(poses_b, k)
    return float(
        np.median([angle(a, b) for i, (a, b) in enumerate(zip(ra, rb, strict=True)) if i != 4])
    )


def demo():
    """A known shift is recovered from a shifted clean field; d = 0 leaves no residual."""
    k = np.array(K, dtype=np.float64)
    t = (np.arange(11) * 4_761_905).astype(np.int64)
    w = np.tile([0.4, -0.3, 0.6], (11, 1)) + np.linspace(0, 0.2, 11)[:, None]
    clean = generate(t, w, k, SHAPE).point_homographies
    d = np.array([310.0, -220.0])
    shifted = np.stack([translate(d) @ q @ translate(-d) for q in clean])
    got = fit_shift(shifted, k)
    assert np.abs(got - d).max() < 5, got
    assert residual(shifted, got, clean, k) < 1e-5
    assert np.abs(fit_shift(clean, k)).max() < 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("reports/shift-model-check.json"))
    args = parser.parse_args()
    demo()
    k = np.array(K, dtype=np.float64)
    ids = sorted(
        p.stem
        for p in listing((ROOT / "test/camera_motion_field").glob("*.npy"))
        if p.stem.isdigit()
    )
    cases = sorted(random.Random("shift-model").sample(ids, args.cases))
    starts = [
        int(x) for x in (ROOT / "test/GyroBlur-Synth_test_starting_point.txt").read_text().split()
    ]
    lines = [r.split() for r in (ROOT / "gyro_test.txt").read_text().splitlines()]
    stream_t = np.array([int(r[0]) for r in lines], np.int64)
    stream_w = np.array([[float(v) for v in r[1:]] for r in lines])
    rows = []
    for case in cases:
        s = starts[int(case) - 1]
        t, w = stream_t[s : s + 11], stream_w[s : s + 11]
        clean = generate(t, w, k, SHAPE).point_homographies
        released = decode(np.load(ROOT / f"test/camera_motion_field/{case}.npy"))
        d = fit_shift(released, k)
        rng = np.random.default_rng(int(case))
        noisy = generate(t, w + rng.normal(EQ3_MEAN, EQ3_STD, (11, 3)), k, SHAPE).point_homographies
        rows.append(
            {
                "case": case,
                "d": d.tolist(),
                "residual_rad": residual(released, d, clean, k),
                "eq3_only_rad": residual(noisy, (0.0, 0.0), clean, k),
                "residual_no_shift_rad": residual(released, (0.0, 0.0), clean, k),
            }
        )
        print("CASE", json.dumps(rows[-1]), flush=True)
    d = np.array([r["d"] for r in rows])
    res, eq3 = (np.array([r[k] for r in rows]) for k in ("residual_rad", "eq3_only_rad"))
    axes = {}
    for i, name in enumerate(("x", "y")):
        axes[name] = {
            "inside_550": float((np.abs(d[:, i]) <= 550).mean()),
            "ks_uniform_500": float(kstest(d[:, i], "uniform", args=(-500, 1000)).statistic),
            "quantiles": np.percentile(d[:, i], [0, 10, 25, 50, 75, 90, 100]).tolist(),
        }
    ok_i = all(a["inside_550"] >= 0.9 and a["ks_uniform_500"] <= 0.15 for a in axes.values())
    ok_ii = float(np.median(res)) <= 2 * float(np.median(eq3))
    summary = {
        "cases": len(rows),
        "d": axes,
        "median_residual_rad": float(np.median(res)),
        "median_eq3_only_rad": float(np.median(eq3)),
        "median_residual_no_shift_rad": float(
            np.median([r["residual_no_shift_rad"] for r in rows])
        ),
        "i_pass": ok_i,
        "ii_pass": ok_ii,
        "verdict": "shift model confirmed" if ok_i and ok_ii else "shift model NOT confirmed",
    }
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
