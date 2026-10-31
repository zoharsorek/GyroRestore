"""019 §32 outlier cause check (the prevalence gate fired: 12/100 > 1.0 σ_n, c1b0e9f; auditor
amendments 1–5; script and rule committed before any output). CPU, forward only.

Frames:
- outliers: the 12 prevalence frames > 1.0 σ_n (SSD benchmarks/s32-prevalence);
- controls: 12 seeded prevalence frames < 0.2 σ_n (seed "s32-cause-controls");
- held-out: the earlier timing-flat family 2370, 5257, 82 (check-A boxes) and 441, 1343, 3691,
  4398 (acceptance windows). They are NOT used to derive anything; they confirm (amendment 5).
Each frame is set up as s32_timing_acceptance.patch: fixed operator, true correction, draw 0,
y_clean without the saturation term, object footprint excluded, region = inner 256² ∧ valid ∧
¬light ∧ ¬footprint. rms = rms(y_clean − model)/σ_n on that region.

Variants (at most one fitted scalar per frame), each reported for every frame:
 (1) timing: δ ∈ [−3, 3] ms step 0.25 (t_d shift), the best grid δ;
 (2) scale: the rotation about the middle pose scaled by s ∈ 0.60…1.50 (s32_extent_fit). A best s
     on a grid edge is reported as "edge", never as a cause (amendment 3);
 (3a) rolling shutter: window row r (frame row top + r) shifted by τ = t_r·(row − 360)/720,
     t_r ∈ {−1, −0.75, …, 1} × the exposure (frame[10] − frame[0]); both signs because the render
     script's readout direction is unreleased (still one scalar). Rendered in 12 bands of 32 rows,
     each band at its centre row's shift; the row-RMS profile (12 bands) is kept as a diagnostic;
 (3b) clipping: the δ = 0 rms with pixels within 3 px of clipped x_gt (any channel ≥ 254/255)
     masked out (no fit).
Diagnostics: (4) full frame vs window (δ = 0 rms over the whole frame's valid ∧ ¬light ∧
¬footprint); (5) localisation: the share of e's energy in the top 5 % of region pixels and the
largest connected component of max_c |e| > 3σ_n (pixels; share of the region).

RULE:
- Assignment: each outlier goes to the variant with the LARGEST rms reduction among (1), (2) (not
  at an edge), (3a), (3b), if that variant ends ≤ 0.5 σ_n; else "unexplained".
- Controls: a fitted variant is valid only if it leaves every control ≤ 0.2 σ_n AND changes each
  by < 0.03 σ_n.
- Adoption: a variant is adopted as THE cause iff it is valid on the controls, explains ≥ 6/12
  outliers, AND explains ≥ half of the held-out family members whose δ = 0 rms is > 0.5 σ_n (if
  none are above 0.5, adoption rests on the outliers and is labelled so).
- Otherwise (no adopted variant): the pre-registered fallback is a GT-side training-data filter,
  rms(y_clean − H′x)/σ_n > 1.0 at the true correction, computed once at data generation and
  stored in the record; it applies to S train and the val monitor alike, never to S-test or the
  real sets; the share removed is disclosed and val is reported with and without it. Localised
  error (top-5 % share and the component, read with (4)) is the evidence for "excluded frame"
  over "fixable model term".

    .venv/bin/python examples/s32_cause_check.py run --out DIR [--part i/n]
    .venv/bin/python examples/s32_cause_check.py summary --out DIR
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from s32_extent_fit import S_GRID, scaled_poses  # noqa: E402
from s32_forward_check import rms  # noqa: E402
from s32_residual_sources2 import DILATE, clean  # noqa: E402
from s32_timing_acceptance import GRID, IDS  # noqa: E402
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

PREVALENCE = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s32-prevalence")
HELD_OUT = (2370, 5257, 82, 441, 1343, 3691, 4398)
RS_GRID = tuple(round(-1.0 + 0.25 * i, 2) for i in range(9))
BANDS, FRAME_H = 12, 720
EXPLAINED, CONTROL_MAX, CONTROL_MOVE = 0.5, 0.2, 0.03
VARIANTS = ("timing", "scale", "rolling_shutter", "clipping")


def frames() -> list[tuple[str, int, tuple[int, int] | None]]:
    rows = [r for p in sorted(PREVALENCE.glob("part_*.json")) for r in json.loads(p.read_text())]
    outliers = sorted(r["case"] for r in rows if r["rms_at_0"] > 1.0)
    inliers = sorted(r["case"] for r in rows if r["rms_at_0"] < CONTROL_MAX)
    controls = sorted(random.Random("s32-cause-controls").sample(inliers, 12))
    boxes = {c: (t, left) for c, t, left in json.loads(IDS.read_text())["secondary"]}
    return ([("outlier", c, None) for c in outliers] + [("control", c, None) for c in controls]
            + [("held_out", c, boxes.get(c)) for c in HELD_OUT])  # fmt: skip


def localisation(e: torch.Tensor, region: torch.Tensor, sn: float) -> dict:
    keep = region[0] > 0
    energy = (e**2).sum(0)[keep]
    top = energy.sort(descending=True).values[: max(1, int(0.05 * len(energy)))]
    big = ((e.abs().amax(0) > 3 * sn) & keep).numpy()
    labelled, n = ndimage.label(big)
    largest = int(np.bincount(labelled.ravel())[1:].max()) if n else 0
    return {"top5_energy_share": float(top.sum() / energy.sum().clamp_min(1e-30)),
            "largest_component_px": largest,
            "largest_component_share": largest / int(keep.sum())}  # fmt: skip


def frame(kind: str, case: int, box, starts, st, mats) -> dict:
    _, p, _ = tab.draw_of(case, 0)
    full = r27.operator(case, p, starts, st, 0, "cpu")
    count = len(full.weights)
    noisy, sharp = r27.observed(case, p, mats)
    light = torch.from_numpy(light_y(noisy))
    if box is None:
        top, left = FramePatches.window(None, full.homographies, full.weights.float(), case)
    else:
        top, left = box
    win = (slice(top, top + WINDOW), slice(left, left + WINDOW))
    hc = crop_homographies(full.homographies, left, top).float()
    region = valid_mask(hc, full.weights.float(), (WINDOW, WINDOW)) & ~light[win] & inner_box()
    row = {"case": case, "perturbation": asdict(p)}
    y_full = clean(row, mats, True)
    diff = ((y_full - clean(row, mats, False)).abs().amax(0) > 1e-6).float()
    foot_full = F.max_pool2d(diff[None, None], 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
    y = y_full[(slice(None), *win)]
    keep = (region & ~foot_full[win]).float()[None]
    support = full.mask.cpu().numpy() if full.mask is not None else np.ones(light.shape, bool)
    sn = max(blind_sigma(noisy.numpy(), support & ~light.numpy()), FLOOR)
    x_full = (torch.from_numpy(np.asarray(sharp)).float() / 255).permute(2, 0, 1)
    x = x_full[(slice(None), *win)]
    g = hprime.geometry(case, 0, p, (top, left), count, starts, st, K)
    truth = labels(asdict(p)).double()

    def render(h, w, image=x, shape=(WINDOW, WINDOW)):
        return MotionBlur(h.float(), w.float(), shape).forward(image)

    def shifted(ms: float):
        pred = truth.clone()
        pred[0] += ms * 1e-3 / SD[0]
        return hprime.poses(g, pred)

    def score(model, mask=keep):
        return rms(y - model, mask) / sn

    base_model = render(*shifted(0.0))
    out = {"kind": kind, "case": case, "box": [top, left], "sigma_n": sn, "count": count}
    out["base"] = score(base_model)
    timing = [score(render(*shifted(d))) for d in GRID]
    i = int(np.argmin(timing))
    out["timing"] = {"rms": timing[i], "best_ms": GRID[i], "curve": timing}
    scale = [score(render(*scaled_poses(g, truth, s))) for s in S_GRID]
    i = int(np.argmin(scale))
    out["scale"] = {"rms": scale[i], "best_s": S_GRID[i], "edge": i in (0, len(S_GRID) - 1)}
    exposure = float(g.frame[-1] - g.frame[0]) * 1e3  # ms
    band = WINDOW // BANDS
    rs, profiles = [], []
    for t_r in RS_GRID:
        model = torch.empty_like(y)
        for b in range(BANDS):
            row_c = top + b * band + band / 2
            model[:, b * band : (b + 1) * band] = render(
                *shifted(t_r * exposure * (row_c - FRAME_H / 2) / FRAME_H)
            )[:, b * band : (b + 1) * band]
        rs.append(score(model))
        bands = [rms((y - model)[:, b * band : (b + 1) * band], keep[:, b * band : (b + 1) * band])
                 / sn for b in range(BANDS)]  # fmt: skip
        profiles.append(bands)
    i = int(np.argmin(rs))
    out["rolling_shutter"] = {"rms": rs[i], "best_t_r": RS_GRID[i],
                              "profile_at_0": profiles[RS_GRID.index(0.0)],
                              "profile_at_best": profiles[i]}  # fmt: skip
    clipped = (x.amax(0) >= 254 / 255).float()[None, None]
    near = F.max_pool2d(clipped, 7, 1, 3)[0] > 0
    out["clipping"] = {"rms": score(base_model, keep * (~near).float()),
                       "masked_share": float((keep * near.float()).sum() / keep.sum())}  # fmt: skip
    gf = hprime.geometry(case, 0, p, (0, 0), count, starts, st, K)
    hf, wf = hprime.poses(gf, truth)
    shape = tuple(light.shape)
    keep_full = (valid_mask(hf.float(), wf.float(), shape) & ~light & ~foot_full).float()[None]
    out["full_frame"] = rms(y_full - render(hf, wf, x_full, shape), keep_full) / sn
    out["localisation"] = localisation(y - base_model, keep, sn)
    return out


def run(out: Path, part: str) -> None:
    i, n = map(int, part.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    rows = []
    for kind, case, box in frames()[i::n]:
        rows.append(frame(kind, case, box, starts, st, mats))
        brief = {k: (v["rms"] if isinstance(v, dict) and "rms" in v else v)
                 for k, v in rows[-1].items() if k not in ("localisation",)}  # fmt: skip
        print(json.dumps(brief), flush=True)
        (out / f"part_{i}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("PART_DONE", flush=True)


def assign(r: dict) -> str:
    gains = {v: r["base"] - r[v]["rms"] for v in VARIANTS if not (v == "scale" and r[v]["edge"])}
    best = max(gains, key=gains.get)
    return best if r[best]["rms"] <= EXPLAINED else "unexplained"


def summary(out: Path) -> None:
    rows = [r for p in sorted(out.glob("part_*.json")) for r in json.loads(p.read_text())]
    for r in rows:
        r["assigned"] = assign(r)
    controls = [r for r in rows if r["kind"] == "control"]
    valid = {v: all(r[v]["rms"] <= CONTROL_MAX and abs(r[v]["rms"] - r["base"]) < CONTROL_MOVE
                    for r in controls) for v in VARIANTS}  # fmt: skip
    outliers = [r for r in rows if r["kind"] == "outlier"]
    held = [r for r in rows if r["kind"] == "held_out" and r["base"] > EXPLAINED]
    counts = {v: sum(r["assigned"] == v for r in outliers) for v in (*VARIANTS, "unexplained")}
    held_counts = {v: sum(r["assigned"] == v for r in held) for v in VARIANTS}
    adopted = [v for v in VARIANTS if valid[v] and counts[v] >= 6
               and (not held or held_counts[v] >= len(held) / 2)]  # fmt: skip
    record = {
        "frames": {k: sum(r["kind"] == k for r in rows)
                   for k in ("outlier", "control", "held_out")},
        "controls_valid": valid, "outlier_assignments": counts,
        "held_out_above_0.5": [r["case"] for r in held], "held_out_assignments": held_counts,
        "adopted": adopted[0] if len(adopted) == 1 else adopted or None,
        "held_out_basis": "held-out family" if held else "outliers only (no held-out above 0.5)",
        "per_frame": [{"kind": r["kind"], "case": r["case"], "base": r["base"],
                       **{v: r[v]["rms"] for v in VARIANTS}, "assigned": r["assigned"],
                       "scale_edge": r["scale"]["edge"], "full_frame": r["full_frame"],
                       **r["localisation"]} for r in rows],
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "per_frame"}))


if __name__ == "__main__":
    mode = sys.argv[1]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    if mode == "run":
        run(out, sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1")
    else:
        summary(out)
