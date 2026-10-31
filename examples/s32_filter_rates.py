"""019 §32 GT-side filter: what each unit would remove (auditor, after the cause check 0690b43;
committed before output). CPU, forward only, on the 100 prevalence frames (c1b0e9f ids), draw 0.

Per frame, ONE full-frame residual map at the true correction (what data generation would store):
  e = y_clean − H′_true x_gt (720×1280, fixed operator), in σ_n units, tiled 32² on the frame grid
  (a tile's value: rms over its counted pixels; tiles with no counted pixel are kept).
Two y_clean definitions, both reported:
  diag: no saturation term, object footprint and light pixels not counted (the cause-check one);
  full: the whole noise-free observation (objects and the saturation term in), every valid pixel
        counted (what a generation-time residual sees without extra masks).
Windows: 4 per frame, FramePatches.window seeds case, 1000+case, 2000+case, 3000+case; the loss
region is inner 256² ∧ valid (the e2e loss mask; light pixels stay in).
Units at τ = 1.0 σ_n:
  (a) window: rejected iff rms of e over the window's loss region (counted pixels) > τ;
      rate = share of windows rejected;
  (b) tile mask: loss pixels in tiles > τ are dropped; rate = share of loss pixels dropped,
      overall and per frame (median, p90, max).
Optional (--maps): |e|/σ_n heat maps (diag) next to x_gt for 1074, 109, 3569 → PNGs on the SSD.

    .venv/bin/python examples/s32_filter_rates.py run --out DIR [--part i/n] [--maps]
    .venv/bin/python examples/s32_filter_rates.py summary --out DIR
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from s32_prevalence import IDS  # noqa: E402
from s32_residual_sources2 import DILATE, clean  # noqa: E402
from s_fair_eval import light_y, stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import hprime, rsblur  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.recipe_head import labels  # noqa: E402
from gyrorestore.training.datasets.frames import (  # noqa: E402
    WINDOW,
    FramePatches,
    crop_homographies,
    inner_box,
)

TAU, TILE, SEEDS = 1.0, 32, (0, 1000, 2000, 3000)
MAPS = (1074, 109, 3569)


def tiles(e2: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """Per-pixel tile value: rms over the tile's counted pixels (0 where none are counted)."""
    pad = (0, (-e2.shape[1]) % TILE, 0, (-e2.shape[0]) % TILE)
    num = F.avg_pool2d(F.pad(e2 * counted, pad)[None, None], TILE)[0, 0]
    den = F.avg_pool2d(F.pad(counted, pad)[None, None], TILE)[0, 0]
    value = (num / den.clamp_min(1e-12)).sqrt() * (den > 0)
    full = value.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1)
    return full[: e2.shape[0], : e2.shape[1]]


def frame(case: int, starts, st, mats, maps_dir: Path | None) -> dict:
    _, p, _ = tab.draw_of(case, 0)
    full = r27.operator(case, p, starts, st, 0, "cpu")
    count = len(full.weights)
    noisy, sharp = r27.observed(case, p, mats)
    light = torch.from_numpy(light_y(noisy))
    support = full.mask.cpu().numpy() if full.mask is not None else np.ones(light.shape, bool)
    sn = max(blind_sigma(noisy.numpy(), support & ~light.numpy()), FLOOR)
    x = (torch.from_numpy(np.asarray(sharp)).float() / 255).permute(2, 0, 1)
    shape = tuple(light.shape)
    g = hprime.geometry(case, 0, p, (0, 0), count, starts, st, K)
    h, w = (t.float() for t in hprime.poses(g, labels(asdict(p)).double()))
    model = MotionBlur(h, w, shape).forward(x)
    valid = valid_mask(h, w, shape)
    row = {"case": case, "perturbation": asdict(p)}
    y_diag = clean(row, mats, True)
    foot = ((y_diag - clean(row, mats, False)).abs().amax(0) > 1e-6).float()
    foot = F.max_pool2d(foot[None, None], 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
    y_full = full_clean(row, mats)
    defs = {
        "diag": (((y_diag - model) / sn).square().mean(0), (valid & ~light & ~foot).float()),
        "full": (((y_full - model) / sn).square().mean(0), valid.float()),
    }
    out = {"case": case, "sigma_n": sn}
    for name, (e2, counted) in defs.items():
        tile = tiles(e2, counted)
        windows, dropped, region_px = [], 0.0, 0.0
        for s in SEEDS:
            top, left = FramePatches.window(None, full.homographies, full.weights.float(), case + s)
            win = (slice(top, top + WINDOW), slice(left, left + WINDOW))
            hc = crop_homographies(full.homographies, left, top).float()
            region = (valid_mask(hc, full.weights.float(), (WINDOW, WINDOW)) & inner_box()).float()
            c = region * counted[win]
            rms = float(((e2[win] * c).sum() / c.sum().clamp_min(1)).sqrt())
            windows.append(rms)
            dropped += float((region * (tile[win] > TAU)).sum())
            region_px += float(region.sum())
        out[name] = {"window_rms": windows, "rejected": sum(r > TAU for r in windows),
                     "pixels_dropped_share": dropped / max(region_px, 1)}  # fmt: skip
    if maps_dir is not None and case in MAPS:
        save_map(case, x, defs["diag"][0].sqrt() * defs["diag"][1], maps_dir)
    return out


def full_clean(row: dict, mats) -> torch.Tensor:
    """The whole noise-free observation: objects and the saturation term in (720×1280)."""
    import s32_forward_check as fc

    saved = fc.WINDOW
    fc.WINDOW = 10_000  # clean_window crops [top : top + WINDOW]: no crop
    try:
        return fc.clean_window(row, mats, 0, 0)
    finally:
        fc.WINDOW = saved


def save_map(case: int, x: torch.Tensor, e: torch.Tensor, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ax[0].imshow(x.permute(1, 2, 0).numpy() ** (1 / 2.2))
    ax[0].set_title(f"case {case}: x_gt (display γ)")
    im = ax[1].imshow(e.numpy(), vmin=0, vmax=5, cmap="magma")
    ax[1].set_title("|e|/σ_n (diag, counted pixels; 0 elsewhere)")
    fig.colorbar(im, ax=ax[1])
    for a in ax:
        a.axis("off")
    fig.savefig(out / f"residual_{case:06d}.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def run(out: Path, part: str, maps: bool) -> None:
    i, n = map(int, part.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    rows = []
    for case in json.loads(IDS.read_text())["fresh"][i::n]:
        rows.append(frame(case, starts, st, mats, out if maps else None))
        print(json.dumps(rows[-1]), flush=True)
        (out / f"part_{i}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("PART_DONE", flush=True)


def summary(out: Path) -> None:
    rows = [r for p in sorted(out.glob("part_*.json")) for r in json.loads(p.read_text())]
    record = {"frames": len(rows), "tau": TAU, "tile": TILE, "windows_per_frame": len(SEEDS)}
    for name in ("diag", "full"):
        per = np.array([r[name]["pixels_dropped_share"] for r in rows])
        record[name] = {
            "a_windows_rejected": sum(r[name]["rejected"] for r in rows) / (len(rows) * len(SEEDS)),
            "a_frames_with_any_rejected": float(np.mean([r[name]["rejected"] > 0 for r in rows])),
            "b_pixels_dropped": float(per.mean()),
            "b_per_frame": {"median": float(np.median(per)), "p90": float(np.quantile(per, 0.9)),
                            "max": float(per.max()), "frames_any": float(np.mean(per > 0))},
        }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    mode = sys.argv[1]
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    if mode == "run":
        part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "0/1"
        run(out, part, "--maps" in sys.argv)
    else:
        summary(out)
