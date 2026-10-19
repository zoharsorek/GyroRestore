#!/usr/bin/env python3
"""019 §12 S oracle-recipe ceiling for H (auditor rule, committed before output): see the doc.

The unshift trajectory gets a 7-parameter recipe (t_d, b, dr) in small-angle rotvec space,
fitted by least squares to the TRUE clean trajectory (oracle: clean gyro). Both arms use the same
restorer; reading = mean(oracle - unshift) >= +0.3 dB with case-bootstrap CI low > 0.

    uv run python examples/s_oracle_recipe.py --finetuned R2A_END --drunet DRUNET --device mps
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import ROOT, SHAPE, fair_field, stream, window  # noqa: E402
from shift_model_check import fit_shift  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import LUMA, K, gyroblur_metrics  # noqa: E402
from gyrorestore.motion_field import decode, resample  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.recipe import centre_shift  # noqa: E402

CASES = [331, 375, 677, 978, 1061, 1095, 1404, 2027, 2401, 2643, 2878, 2991, 2992, 3177, 3793,
         4105, 4291, 4789, 5276, 5372]  # fmt: skip
KM = np.array(K, dtype=np.float64)
# §9F frozen bounds (d8b28e8 ruling, recipe_ablation.bounds() at 3a3b4d9): t_d s, b rad/s, dr rad
T_D, B_RATE, DR = 0.005, np.array([0.0529, 0.0500, 0.0552]), np.array([0.0261, 0.0314, 0.0292])
GRID = np.array([[x, y, 1.0] for x in np.linspace(0, 1279, 9) for y in np.linspace(0, 719, 9)])


def apply(poses, p):
    """Recipe p = (t, bx, by, bz, drx, dry, drz) on point homographies; p = 0 is the identity."""
    v = Rotation.from_matrix(np.linalg.inv(KM) @ poses @ KM).as_rotvec()
    s = np.linspace(0, 1, len(v))
    v = interp1d(s, v, axis=0, fill_value="extrapolate")(s + p[0])
    v = v + np.outer(s - 0.5, p[1:4])
    v = v @ Rotation.from_rotvec(p[4:7]).as_matrix().T
    return KM @ Rotation.from_rotvec(v).as_matrix() @ np.linalg.inv(KM)


def displacement(a, b):
    qa, qb = np.einsum("kij,nj->kni", a, GRID), np.einsum("kij,nj->kni", b, GRID)
    return (qa[..., :2] / qa[..., 2:] - qb[..., :2] / qb[..., 2:]).ravel()


def limits(exposure):
    """§9F bounds in this parametrisation: t in exposure fractions, b in rad over the exposure."""
    return np.concatenate([[T_D / exposure], B_RATE * exposure, DR])


def fit(poses, truth, bound=None):
    lim = (-np.inf, np.inf) if bound is None else (-bound, bound)
    r = least_squares(
        lambda p: displacement(apply(poses, p), truth), np.zeros(7), x_scale=1e-3, bounds=lim
    )
    return r.x


def operator(poses):
    w = np.ones(len(poses))
    w[[0, -1]] = 0.5
    return torch.from_numpy(np.linalg.inv(poses)), torch.from_numpy(w / w.sum())


def case_arms(case, starts, st, mats, bounded=False):
    """Unshift and oracle operators, the dev input and the per-case log."""
    observed, reference, light, h_true, w_true = u018_pilot.dev_case(ROOT, case, starts, st, mats)
    vectors, _, _ = fair_field(case, *window(case, starts, st))
    field = decode(vectors)
    count = field.pose_count(2.0)
    poses = resample(
        centre_shift(field.point_homographies, -fit_shift(field.point_homographies, KM)), count, KM
    )
    truth = resample(np.linalg.inv(h_true.numpy()), count, KM)
    t_ns, _ = window(case, starts, st)
    bound = limits((t_ns[-1] - t_ns[0]) * 1e-9) if bounded else None
    p = fit(poses, truth, bound)
    oracle = apply(poses, p)
    ops = {"true": (h_true, w_true), "unshift": operator(poses), "oracle": operator(oracle)}
    ops = {k: MotionBlur(h.float(), w.float(), SHAPE, cache_entries=0) for k, (h, w) in ops.items()}
    sharp = np.asarray(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"), np.float32)
    x = torch.from_numpy(sharp / 255 @ LUMA)[None]
    with torch.no_grad():
        out = {k: op.forward(x)[0].numpy() for k, op in ops.items()}
    mask = np.logical_and.reduce([op.mask.numpy() for op in ops.values()])
    log = {
        "case": case,
        "params": p.tolist(),
        "at_bound": None if bound is None else (np.abs(p) >= 0.999 * bound).tolist(),
        "geo_rms_unshift": float(np.sqrt(np.mean(displacement(poses, truth) ** 2))),
        "geo_rms_oracle": float(np.sqrt(np.mean(displacement(oracle, truth) ** 2))),
    } | {f"fwd_rms_{k}": float(np.sqrt(np.mean((out[k] - out["true"])[mask] ** 2))) for k in ("unshift", "oracle")}  # fmt: skip  # noqa: E501
    return observed, reference, light, {k: ops[k] for k in ("unshift", "oracle")}, log


def bootstrap_low(x, draws=10_000):
    rng = np.random.default_rng(0)
    return float(np.percentile([np.mean(rng.choice(x, len(x))) for _ in range(draws)], 2.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--cases", type=int, nargs="*", default=CASES, help="smoke only")
    parser.add_argument("--bounded", action="store_true", help="§9F frozen bounds (amendment)")
    args = parser.parse_args()
    device = torch.device(args.device)
    model = restorer(args.drunet, args.finetuned, device)
    starts, st = stream()
    mats = rsblur.matrices()
    rows = []
    for case in args.cases:
        observed, reference, light, ops, log = case_arms(case, starts, st, mats, args.bounded)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        for arm, op in ops.items():
            op = MotionBlur(
                op.homographies.to(device), op.weights.to(device), SHAPE, cache_entries=0
            )
            support = op.mask.cpu().numpy() & ~light
            sigma, context = noise(observed.numpy(), support)
            mask = torch.from_numpy(support).to(device)[None].expand(3, -1, -1)
            with torch.no_grad():
                out, _ = model(y, sigma, op, mask, context=context)
            log[f"{arm}_psnr"] = gyroblur_metrics(out.cpu(), reference)["psnr_db"]
        rows.append(log)
        print("ROW", json.dumps(log), flush=True)
    delta = [r["oracle_psnr"] - r["unshift_psnr"] for r in rows]
    summary = {
        "cases": [r["case"] for r in rows],
        "delta": delta,
        "mean_delta": float(np.mean(delta)),
        "ci95_low": bootstrap_low(delta),
        "positive": int(sum(d > 0 for d in delta)),
        "median_fwd_rms": {a: float(np.median([r[f"fwd_rms_{a}"] for r in rows])) for a in ("unshift", "oracle")},  # noqa: E501
        "median_geo_rms": {a: float(np.median([r[f"geo_rms_{a}"] for r in rows])) for a in ("unshift", "oracle")},  # noqa: E501
    }  # fmt: skip
    import hashlib

    summary["restorer_sha"] = hashlib.sha256(Path(args.finetuned).read_bytes()).hexdigest()
    if args.bounded:
        names = ["t", "bx", "by", "bz", "drx", "dry", "drz"]
        summary["at_bound_share"] = dict(
            zip(names, np.mean([r["at_bound"] for r in rows], 0).tolist(), strict=True)
        )
    summary["worth_proposing"] = bool(summary["mean_delta"] >= 0.3 and summary["ci95_low"] > 0)
    if args.cases == CASES:
        Path(f"reports/s-oracle-recipe{'-bounded' if args.bounded else ''}.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n"
        )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
