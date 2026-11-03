#!/usr/bin/env python3
"""019 §34, auditor T3: how much of step 1's gain is the OIS-gain term? Re-scores the 102 frames
with the §32 RecipeNet's and the true correction, each with log_ois set to 0 (no OIS
correction), on the step-1 masks and full-frame GyroDeblurNet. Compared against step 1's own
rows (gdn_full, gdn_recipe, gdn_true). Descriptive design input, not a gate.

    python examples/s34_ois.py --frames DIR --gyro DIR --chain-ckpt CKPT --gdn GDN_PT
        --step1-rows ROWS_JSONL --out DIR [--device cpu --limit N]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s33_eval import chain_recipe, lower_bound, psnr  # noqa: E402

from gyrorestore import gyrodeblur, hprime, kernel_set  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.operator import valid_mask  # noqa: E402
from gyrorestore.recipe_head import FIELDS  # noqa: E402
from gyrorestore.training.configs.s32.e2e import VAL_MONITOR  # noqa: E402
from gyrorestore.training.datasets.chain import collate  # noqa: E402
from gyrorestore.training.datasets.frames import (  # noqa: E402
    WINDOW,
    FramePatches,
    crop_homographies,
    inner_box,
)

OIS = FIELDS.index("log_ois")


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--frames", "--gyro", "--chain-ckpt", "--gdn", "--step1-rows", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--limit", type=int, default=0)
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    step1 = {r["case"]: r for r in map(json.loads, Path(args.step1_rows).read_text().splitlines())}
    val = FramePatches(args.frames, "val", args.gyro, cases=VAL_MONITOR, field=True)
    stream = hprime.stream(args.gyro)
    recipe = chain_recipe(args.chain_ckpt, dev)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    n = len(val) if not args.limit else args.limit
    rows = []
    with open(out / "rows.jsonl", "w") as fh, torch.no_grad():
        for i in range(n):
            b = collate([val[i]])
            row = val.record(i)
            case = int(b.case[0])
            top, left = (int(v) for v in b.box[0])
            pred = recipe(b.inputs_h.to(dev), b.sigma_n.to(dev), b.gyro.to(dev))[0].cpu()
            h, w = hprime.poses(b.geometry[0], pred)
            valid = valid_mask(h.float(), w.float(), (WINDOW, WINDOW))
            if not (valid & (b.light[0, 0] == 0)).any():
                hc = crop_homographies(row["homographies"], left, top).float()
                valid = valid_mask(hc, row["weights"].float(), (WINDOW, WINDOW))
            mask = (valid & inner_box() & b.tile_ok[0])[None, None].to(dev)
            assert float(mask.sum()) == step1[case]["mask_px"], f"case {case}: mask != step 1"
            y_full = row["y"].float().to(dev)
            g = hprime.geometry(case, int(row["draw"]), row["perturbation"], (0, 0),
                                len(row["weights"]), *stream, K)  # fmt: skip
            rec = {"case": case, "log_ois_pred": float(pred[OIS]),
                   "log_ois_true": float(b.recipe[0, OIS])}  # fmt: skip
            for name, p in (("recipe_no_ois", pred), ("true_no_ois", b.recipe[0].clone())):
                p = p.clone()
                p[OIS] = 0.0
                field = kernel_set.fair_field(g, case, 0, 0, (720, 1280), p).to(dev)
                x = gyrodeblur.predict(gdn, y_full, field)[None]
                x = x[..., top : top + WINDOW, left : left + WINDOW]
                rec[f"{name}_psnr"] = psnr(x[0], b.sharp[0].to(dev), mask[0])
            rows.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"FRAME {i} case {case}", flush=True)
    rng = np.random.default_rng(0)
    full = np.array([step1[r["case"]]["gdn_full_psnr"] for r in rows])
    summary = {"frames": len(rows), "device": args.device}
    for name, ref in (("recipe_no_ois", "gdn_recipe"), ("true_no_ois", "gdn_true")):
        d = np.array([r[f"{name}_psnr"] for r in rows]) - full
        with_ois = np.array([step1[r["case"]][f"{ref}_psnr"] for r in rows]) - full
        summary[name] = {"gain": float(d.mean()), "lower_bound": lower_bound(d, rng),
                         "median": float(np.median(d)),
                         "gain_with_ois": float(with_ois.mean())}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    sys.exit(main())
