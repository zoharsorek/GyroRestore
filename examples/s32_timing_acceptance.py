"""019 §32 timing fix, acceptance (fix rule 2c3522b item 2 + auditor conditions 1 and 3; committed
before output). Operator: the fixed one (hprime R1 knots), true correction, the frame's v1 pose
count. Patches: reports/s32/timing_acceptance_ids.json — 24 FRESH train frames (primary) and the
original 24 check-A patches (secondary). CPU, forward only; y_clean without the saturation term,
object footprint excluded, loss region = inner 256² ∧ valid ∧ ¬light_y.

Per patch: rms(y_clean − H′(δ) x_gt)/σ_n for δ ∈ GRID (t_d shift); the best δ refined by a parabola
through the 3 grid points around the grid minimum (sub-grid). Density: rms(H′ x − H′_8× x)/σ_n at
δ = 0 (H′_8×: 8× the pose count, same R1 trajectory).
PASS (primary set) iff median best δ within ±0.25 ms of 0 AND ≥ 2/3 of patches within ±0.5 ms;
a remaining shared offset is a second cause (named, not absorbed). Density OK iff its median
≤ 0.02 σ_n (else every cost quote is void until re-measured).

    .venv/bin/python examples/s32_timing_acceptance.py --out DIR [--set fresh|secondary]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from s32_forward_check import rms  # noqa: E402
from s32_residual_sources2 import DILATE, clean  # noqa: E402
from s_fair_eval import light_y, stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import hprime, rsblur  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.recipe_head import SD, labels  # noqa: E402
from gyrorestore.training.datasets.frames import (  # noqa: E402
    WINDOW,
    FramePatches,
    crop_homographies,
    inner_box,
)

IDS = Path("reports/s32/timing_acceptance_ids.json")
GRID = tuple(round(-3.0 + 0.25 * i, 2) for i in range(25))
DENSE = 8


def subgrid(xs: list[float], ys: list[float]) -> float:
    """Vertex of the parabola through the grid minimum and its neighbours (edge: the minimum)."""
    i = int(np.argmin(ys))
    if i in (0, len(xs) - 1):
        return xs[i]
    (x0, x1, _), (y0, y1, y2) = xs[i - 1 : i + 2], ys[i - 1 : i + 2]
    den = y0 - 2 * y1 + y2
    return x1 if den <= 0 else x1 + 0.5 * (x1 - x0) * (y0 - y2) / den


def patch(case: int, box, starts, st, mats) -> dict:
    _, p, _ = tab.draw_of(case, 0)
    full = r27.operator(case, p, starts, st, 0, "cpu")
    count = len(full.weights)
    noisy, sharp = r27.observed(case, p, mats)
    light = torch.from_numpy(light_y(noisy))
    if box is None:  # FramePatches' seeded train window on this frame's H
        top, left = FramePatches.window(None, full.homographies, full.weights.float(), case)
    else:
        top, left = box
    win = (slice(top, top + WINDOW), slice(left, left + WINDOW))
    hc = crop_homographies(full.homographies, left, top).float()
    region = valid_mask(hc, full.weights.float(), (WINDOW, WINDOW)) & ~light[win] & inner_box()
    row = {"case": case, "perturbation": asdict(p)}
    y = clean(row, mats, True)[(slice(None), *win)]
    foot = ((y - clean(row, mats, False)[(slice(None), *win)]).abs().amax(0) > 1e-6).float()
    foot = F.max_pool2d(foot[None, None], 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
    keep = (region & ~foot).float()[None]
    support = full.mask.cpu().numpy() if full.mask is not None else np.ones(light.shape, bool)
    sn = max(blind_sigma(noisy.numpy(), support & ~light.numpy()), FLOOR)
    x = (torch.from_numpy(np.asarray(sharp)).float() / 255).permute(2, 0, 1)[(slice(None), *win)]
    g = hprime.geometry(case, 0, p, (top, left), count, starts, st, K)
    truth = labels(asdict(p))

    def score(gg, d):
        pred = truth.double().clone()
        pred[0] += d * 1e-3 / SD[0]
        h, w = hprime.poses(gg, pred)
        return MotionBlur(h.float(), w.float(), (WINDOW, WINDOW)).forward(x)

    curve = [rms(y - score(g, d), keep) / sn for d in GRID]
    dense = score(replace(g, count=(count - 1) * DENSE + 1), 0.0)
    return {"case": case, "box": [top, left], "sigma_n": sn, "count": count,
            "curve": dict(zip(map(str, GRID), curve, strict=True)),
            "best_ms": subgrid(list(GRID), curve), "rms_at_0": curve[GRID.index(0.0)],
            "density": rms(score(g, 0.0) - dense, keep) / sn}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", choices=("fresh", "secondary"), default="fresh")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = json.loads(IDS.read_text())
    todo = (
        [(c, None) for c in ids["fresh"]]
        if a.set == "fresh"
        else [(c, (t, left)) for c, t, left in ids["secondary"]]
    )
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    rows = []
    for case, box in todo:
        rows.append(patch(case, box, starts, st, mats))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "curve"}), flush=True)
        (a.out / f"{a.set}.json").write_text(json.dumps(rows, indent=1) + "\n")
    best = np.array([r["best_ms"] for r in rows])
    dens = float(np.median([r["density"] for r in rows]))
    summary = {"set": a.set, "ids_sha256": ids["sha256"], "median_best_ms": float(np.median(best)),
               "share_within_0.5": float(np.mean(np.abs(best) <= 0.5)),
               "pass": bool(abs(np.median(best)) <= 0.25 and np.mean(np.abs(best) <= 0.5) >= 2 / 3),
               "median_rms_at_0": float(np.median([r["rms_at_0"] for r in rows])),
               "median_density": dens, "density_ok": dens <= 0.02}  # fmt: skip
    (a.out / f"{a.set}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    print("ACCEPTANCE_DONE", flush=True)


if __name__ == "__main__":
    main()
