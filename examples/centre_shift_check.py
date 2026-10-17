#!/usr/bin/env python3
"""019 §10 item 4: can the recipe (t_d, b, dr, w) absorb B6's rotational-centre shift?

PROTOCOL (thesis_auditor, 17 Oct; local, free, nothing restored or selected):
  Shift     the supplement (S2) adds a rotational-centre shift d ~ U[-500, 500] px per image
            axis, following Hu et al.; train.py is unreleased. Modelled here as rotation about
            the image point c + d: H'_k = K_d R_k K_d^-1, K_d = K with its principal point + d,
            R_k the clean exposure rotations (exposure_homographies, no nuisance).
  Cases     40 of the 018 150 dev subset, random.Random("c-shift"); S gyro samples s..s+10, the
            exposure spanning them, 9 poses; d drawn per case with numpy default_rng(case).
  Fit       the recipe (7 nuisances + w) minimising the squared reprojection gap to H' over a
            9 x 5 probe grid on the 1280 x 720 frame and all poses (LBFGS from zero, float64).
  Report    per case: the shift's own effect (max probe gap H vs H', px), the residual after
            the best recipe fit (px), the blur extent (max probe path, px), and whether the fit
            lies inside the §9F bounds. Summary: medians and p90.

    uv run python examples/centre_shift_check.py [--cases 40]
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from recipe_ablation import bounds  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.geometry import exposure_homographies  # noqa: E402

POSES, ROOT = 9, Path("data/GyroBlur-Synth")


def probes():
    xs, ys = np.meshgrid(np.linspace(0, 1279, 9), np.linspace(0, 719, 5))
    return torch.tensor(np.stack([xs.ravel(), ys.ravel(), np.ones(45)], 1), dtype=torch.float64)


def project(h, p):
    q = torch.einsum("kij,nj->kni", h, p)
    return q[..., :2] / q[..., 2:]


def window(case, starts, stream):
    s = starts[case - 1]
    t = torch.tensor((stream[0][s : s + 11] - stream[0][s]) * 1e-9, dtype=torch.float64)
    return t, torch.tensor(stream[1][s : s + 11], dtype=torch.float64)


def homographies(t, w, k, theta=None):
    """Exposure t[0]..t[-1]; edge rates held 20 ms beyond it so t_d can move (as §9F's window)."""
    if theta is not None:  # t_d kept inside §9F's ±15 ms window (the padded gyro brackets it)
        theta = torch.cat([0.015 * torch.tanh(theta[:1] / 0.015), theta[1:]])
    nuisance = None if theta is None else theta[:7]
    translation = None if theta is None else theta[7:]
    tp = torch.cat([t[:1] - 0.02, t, t[-1:] + 0.02])
    wp = torch.cat([w[:1], w, w[-1:]])
    h, _ = exposure_homographies(tp, wp, k, float(t[0]), float(t[-1]), samples=POSES,
                                 nuisance=nuisance, translation=translation)  # fmt: skip
    return h


def shifted(h, k, d):
    kd = k.clone()
    kd[:2, 2] += d
    rotations = torch.linalg.inv(k) @ h @ k
    return kd @ rotations @ torch.linalg.inv(kd)


def check(t, w, k, d):
    p = probes()
    clean = homographies(t, w, k)
    target = project(shifted(clean, k, d), p)
    effect = float((project(clean, p) - target).norm(dim=-1).max())
    extent = float((project(clean, p) - project(clean[POSES // 2 : POSES // 2 + 1], p))
                   .norm(dim=-1).max())  # fmt: skip
    theta = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        value = (project(homographies(t, w, k, theta), p) - target).square().sum()
        value.backward()
        return value

    opt.step(loss)
    with torch.no_grad():
        fitted = project(homographies(t, w, k, theta), p)
        residual = float((fitted - target).norm(dim=-1).max())
        value = torch.cat([0.015 * torch.tanh(theta[:1] / 0.015), theta[1:]])
        inside = bool((value.abs() <= bounds()).all())
    return {"effect_px": effect, "residual_px": residual, "extent_px": extent,
            "inside_bounds": inside, "theta": value.tolist()}  # fmt: skip


def demo():
    """d = 0 has no effect; a pure roll with d != 0 is a translation the recipe can absorb."""
    k = torch.tensor(K, dtype=torch.float64)
    t = torch.linspace(0, 0.0476, 11, dtype=torch.float64)
    w = torch.zeros(11, 3, dtype=torch.float64)
    w[:, 2] = 0.3
    assert check(t, w, k, torch.zeros(2, dtype=torch.float64))["effect_px"] < 1e-9
    out = check(t, w, k, torch.tensor([400.0, -300.0], dtype=torch.float64))
    assert out["effect_px"] > 1.0 and out["residual_px"] < 0.05 * out["effect_px"], out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("reports/centre-shift-check.json"))
    args = parser.parse_args()
    demo()
    subset = json.loads(Path("reports/u018-subset150.json").read_text())["ids"]
    cases = sorted(random.Random("c-shift").sample(subset, args.cases))
    starts = [int(x) for x in (ROOT / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    rows = [r.split() for r in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in rows], np.int64),
              np.array([[float(v) for v in r[1:]] for r in rows]))  # fmt: skip
    k = torch.tensor(K, dtype=torch.float64)
    out = []
    for case in cases:
        d = torch.tensor(np.random.default_rng(case).uniform(-500, 500, 2), dtype=torch.float64)
        t, w = window(case, starts, stream)
        out.append({"case": case, "d": d.tolist()} | check(t, w, k, d))
        print("CASE", json.dumps({k: v for k, v in out[-1].items() if k != "theta"}), flush=True)
    summary = {}
    for key in ("effect_px", "residual_px", "extent_px"):
        v = np.array([r[key] for r in out])
        summary[key] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
    summary["residual_over_effect_median"] = float(
        np.median([r["residual_px"] / max(r["effect_px"], 1e-9) for r in out]))  # fmt: skip
    summary["inside_bounds"] = sum(r["inside_bounds"] for r in out)
    args.out.write_text(json.dumps({"cases": len(out), "summary": summary, "rows": out},
                                   indent=1) + "\n")  # fmt: skip
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
