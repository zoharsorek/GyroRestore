"""019 §32 diagnostic, follow-up to s32_residual_sources (committed before output): the 4 patches
saturation does not explain (2370, 5257, 82, 58) plus the 5 near-exact controls. CPU, forward only,
y_clean without the saturation term (rsblur sat_mask = 0) throughout.

  (o) drawn object: its footprint = pixels where y_clean with the object differs from y_clean
      without it (> 1e-6, dilated by 9 px); rms(y_clean − H′ x) with the footprint excluded.
  (t) h2 timing: the true correction's t_d shifted by δ ∈ DELTAS_MS (the label's t_d entry moved by
      δ / SD[0]); rms per δ, with the object footprint excluded.
Reading (multiples of σ_n): a patch whose rms drops below 0.4 σ_n under (o) is explained by the
deliberate object; under (t) at some δ ≠ 0 by timing (report δ; a shared δ across patches = a
convention offset, a patch-specific one = acceleration). Neither = open. Diagnostic only.

    .venv/bin/python examples/s32_residual_sources2.py --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from s32_forward_check import rms  # noqa: E402
from s32_landscape import DEV, GYRO  # noqa: E402

from gyrorestore import hprime, perturb, rsblur  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.recipe_head import SD  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402

CASES = (2370, 5257, 82, 58, 5236, 5434, 4620, 1412, 134)
DELTAS_MS = (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0)
DILATE = 9


def clean(row: dict, mats, objects: bool) -> torch.Tensor:
    """Noise-free observation without the saturation term, with or without the drawn object."""
    case, p = int(row["case"]), perturb.Perturbation(**row["perturbation"])
    if not objects:
        p = perturb.Perturbation(**{**row["perturbation"], "obj": {}})
    image = Image.open(r27.ROOT / f"train/sat_mask/{case:06d}.png").convert("RGB")
    sat = torch.zeros_like(torch.from_numpy(np.array(image, np.float32)))
    draw = rsblur.sample(np.random.default_rng(case))
    return rsblur.synthesize(r27.read_clean(case, p), sat, draw, mats, noise=False).permute(2, 0, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mats = rsblur.matrices()
    train = FramePatches(str(DEV / "frames"), "train", GYRO)
    val = FramePatches(str(DEV / "frames"), "val", GYRO)
    items = [(train, (i % len(train), 1000 + i)) for i in range(16)]
    items += [(val, i) for i in range(8)]
    rows = []
    for ds, index in items:
        batch = ds.collate_fn([ds[index]]).to("cpu")
        case = int(batch.case[0])
        if case not in CASES:
            continue
        row = ds.record(index[0] if isinstance(index, tuple) else index)
        top, left = (int(v) for v in batch.box[0])
        win = (slice(None), slice(top, top + WINDOW), slice(left, left + WINDOW))
        g, pred = batch.geometry[0], batch.recipe[0]
        h, w = (t.float() for t in hprime.poses(g, pred))
        region = valid_mask(h, w, (WINDOW, WINDOW)) & ~batch.light[0, 0].bool() & inner_box()
        y_obj, y_bg = clean(row, mats, True)[win], clean(row, mats, False)[win]
        footprint = ((y_obj - y_bg).abs().amax(0) > 1e-6).float()[None, None]
        footprint = F.max_pool2d(footprint, 2 * DILATE + 1, 1, DILATE)[0, 0] > 0
        keep = (region & ~footprint).float()[None]
        x, sn = batch.sharp[0], float(batch.sigma_n[0])
        timing = {}
        for d in DELTAS_MS:
            shifted = pred.clone()
            shifted[0] += d * 1e-3 / SD[0]
            hd, wd = (t.float() for t in hprime.poses(g, shifted))
            model = MotionBlur(hd, wd, (WINDOW, WINDOW)).forward(x)
            timing[str(d)] = rms(y_obj - model, keep) / sn
            if d == 0.0:
                with_object = rms(y_obj - model, region.float()[None]) / sn
        best = min(timing, key=timing.get)
        out = {"case": case, "sigma_n": sn, "object": bool(row["perturbation"]["obj"]),
               "footprint_share": float((footprint & region).sum() / region.sum().clamp_min(1)),
               "rms_with_object": with_object, "rms_object_excluded": timing["0.0"],
               "timing": timing, "best_delta_ms": float(best),
               "rms_best": timing[best]}  # fmt: skip
        rows.append(out)
        print(json.dumps(out), flush=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("SOURCES2_DONE", flush=True)


if __name__ == "__main__":
    main()
