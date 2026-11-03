#!/usr/bin/env python3
"""019 §34 step 1: how much does correcting GyroDeblurNet's motion input help? Forward only, no
training. The 102 val-monitor frames of s32-fast on the §32 masks (as s33_eval.py, asserted
against the s32-val-baselines rows), the published GyroDeblurNet on the FULL 720×1280 frame,
cropped to the §32 window, with three input fields:

  gdn_full    the B6-fair field (the uncorrected corrupted gyro; s33's baseline, = s32 gdn_fair)
  gdn_true    the same rates corrected with the record's TRUE recipe labels (a perfect RecipeNet:
              t_d, bias, OIS gain, dr removed; white noise, supplement noise and centre shift
              kept, as RecipeNet cannot model them)
  gdn_recipe  corrected with the §32 chain RecipeNet's prediction (the existing RecipeNet)

GyroDeblurNet on the clean gyro (no corruption at all) is already in the s32 rows (gdn_clean).
Readings (pre-registered in 019 §34): mean clamped PSNR per arm; paired gain of gdn_true and of
gdn_recipe over gdn_full with the one-sided 95 % bootstrap lower bound (10k, rng 0); the 43
leaked / 59 clean split; the 3 blow-up cases; pooled L1; frames with L1 > 0.1.

    python examples/s34_ceiling.py --frames DIR --gyro DIR --chain-ckpt CKPT --gdn GDN_PT
        --baselines ROWS_JSONL --out DIR [--device cuda --limit N]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s33_eval import (  # noqa: E402
    BLOWUPS,
    BOX,
    REPORTS,
    chain_recipe,
    lower_bound,
    model_from,
    psnr,
    sha256,
)

from gyrorestore import gyrodeblur, hprime, kernel_set  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.operator import valid_mask  # noqa: E402
from gyrorestore.recipe_head import FIELDS  # noqa: E402
from gyrorestore.training.callbacks import encode_display  # noqa: E402
from gyrorestore.training.configs.s32.e2e import VAL_MONITOR  # noqa: E402
from gyrorestore.training.datasets.chain import collate  # noqa: E402
from gyrorestore.training.datasets.frames import (  # noqa: E402
    WINDOW,
    FramePatches,
    crop_homographies,
    inner_box,
)
from gyrorestore.training.losses.chain import masked_l1  # noqa: E402

ARMS = ("identity", "gdn_full", "gdn_true", "gdn_recipe")
OIS = FIELDS.index("log_ois")


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--frames", "--gyro", "--chain-ckpt", "--gdn", "--baselines", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--device", default="cuda")
    a.add_argument("--limit", type=int, default=0, help="first N frames (mechanics only)")
    a.add_argument("--no-ois", action="store_true", help="gdn_true/gdn_recipe with log_ois = 0")
    a.add_argument(
        "--mask-ckpt",
        help="§32 chain checkpoint fixing the scoring mask (default: "
        "--chain-ckpt, which is otherwise only the evaluated RecipeNet)",
    )
    a.add_argument(
        "--model-ckpt",
        help="§34 arm D: evaluate the whole model (RecipeNet + ΔV) as "
        "gdn_recipe instead of a RecipeNet's field",
    )
    a.add_argument("--config", default="gyrorestore.training.configs.s33.kset:arm_d")
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    ref = {r["case"]: r for r in map(json.loads, Path(args.baselines).read_text().splitlines())}
    leaked = set(json.loads((REPORTS / "leaked_val.json").read_text())["leaked"])
    val = FramePatches(args.frames, "val", args.gyro, cases=VAL_MONITOR, field=True)
    stream = hprime.stream(args.gyro)
    recipe = chain_recipe(args.chain_ckpt, dev)
    mask_recipe = chain_recipe(args.mask_ckpt or args.chain_ckpt, dev)  # the §32 mask, fixed
    model = model_from(args.config, args.model_ckpt, args.gdn, dev) if args.model_ckpt else None
    dv_stats, field_err = [], {}
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    rows, pooled = [], {k: [0.0, 0.0] for k in ARMS}
    n = len(val) if not args.limit else args.limit
    with open(out / "rows.jsonl", "w") as fh, torch.no_grad():
        for i in range(n):
            b = collate([val[i]])
            row = val.record(i)
            case = int(b.case[0])
            top, left = (int(v) for v in b.box[0])
            assert (top, left) == BOX, f"case {case}: window {top, left} != §32 {BOX}"
            ins = (b.inputs_h.to(dev), b.sigma_n.to(dev), b.gyro.to(dev))
            pred = recipe(*ins)[0]
            true = b.recipe[0].clone()
            if args.no_ois:  # 019 §34 arm C: the OIS-gain term is not corrected
                pred, true = pred.clone(), true
                pred[OIS] = true[OIS] = 0.0
            h, w = hprime.poses(b.geometry[0], mask_recipe(*ins)[0])  # the scoring mask
            valid = valid_mask(h.float(), w.float(), (WINDOW, WINDOW))
            if not (valid & (b.light[0, 0] == 0)).any():
                hc = crop_homographies(row["homographies"], left, top).float()
                valid = valid_mask(hc, row["weights"].float(), (WINDOW, WINDOW))
            mask = (valid & inner_box() & b.tile_ok[0])[None, None].to(dev)
            assert float(mask.sum()) == ref[case]["mask_px"], f"case {case}: mask != §32 rows"
            y_full = row["y"].float().to(dev)
            g_full = hprime.geometry(case, int(row["draw"]), row["perturbation"], (0, 0),
                                     len(row["weights"]), *stream, K)  # fmt: skip

            def run(p, y_full=y_full, g_full=g_full, case=case, top=top, left=left):
                field = kernel_set.fair_field(g_full, case, 0, 0, (720, 1280), p).to(dev)
                x = gyrodeblur.predict(gdn, y_full, field)[None]
                return x[..., top : top + WINDOW, left : left + WINDOW]

            xs = {"identity": b.y.to(dev), "gdn_full": run(None), "gdn_true": run(true)}
            if model is None:
                xs["gdn_recipe"] = run(pred.cpu())
            else:  # arm D at full frame: its own RecipeNet, native field and ΔV
                mo = model(y_full[None], None, [g_full], *ins, case=b.case, box=None)
                xs["gdn_recipe"] = mo["x_hat"][..., top : top + WINDOW, left : left + WINDOW]
                pred = mo["recipe"][0].clone()
                pred[OIS] = 0.0
                dv = mo["dv"].abs()
                dv_stats.append([float(dv.mean()), float(dv.flatten().quantile(0.99))])
                # D1 (auditor): field error vs the true-corrected field without OIS (the oracle's)
                v_true, v_fair, v_rec = (kernel_set.fair_field(g_full, case, 0, 0, (720, 1280), p)
                                         for p in (true, None, pred.cpu()))  # fmt: skip
                fields = {"fair": v_fair, "recipe": v_rec, "final": v_rec + mo["dv"][0].cpu()}
                for name, v in fields.items():
                    e = (v - v_true).abs().flatten()
                    field_err.setdefault(name, []).append(
                        [float(e.mean()), float(e.quantile(0.99))]
                    )
            t = b.sharp.to(dev)
            rec = {"case": case, "leaked": case in leaked, "mask_px": float(mask.sum()),
                   "recipe_pred": pred.cpu().tolist(),
                   "recipe_true": b.recipe[0].tolist()}  # fmt: skip
            for k, x in xs.items():
                rec[f"{k}_l1"] = float(masked_l1(x, t, mask))
                rec[f"{k}_psnr"] = psnr(x[0], t[0], mask[0])
                pooled[k][0] += float(((x - t).abs() * mask).sum())
                pooled[k][1] += float(mask.sum()) * 3
            rec["gdn_full_vs_s32_db"] = rec["gdn_full_psnr"] - ref[case]["gdn_fair_psnr"]
            rows.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            tiles = [xs[k][0] for k in ARMS] + [t[0]]
            Image.fromarray(np.concatenate([encode_display(v) for v in tiles], 1)).save(
                out / "panels" / f"case{case:06d}.png"
            )
            print(f"FRAME {i} case {case}", flush=True)
    rng = np.random.default_rng(0)
    col = lambda k: np.array([r[f"{k}_psnr"] for r in rows])  # noqa: E731
    lk = np.array([r["leaked"] for r in rows])
    summary = {"frames": len(rows), "gdn_sha256": sha256(Path(args.gdn)),
               "chain_ckpt_sha256": sha256(Path(args.chain_ckpt)), "arms": {},
               "gdn_full_vs_s32_max_abs_db": float(np.abs([r["gdn_full_vs_s32_db"]
                                                           for r in rows]).max())}  # fmt: skip
    for k in ARMS:
        summary["arms"][k] = {
            "mean_psnr": float(col(k).mean()), "pooled_l1": pooled[k][0] / pooled[k][1],
            "l1_over_0.1": sum(r[f"{k}_l1"] > 0.1 for r in rows),
            "blowup_cases": {c: next((r[f"{k}_psnr"] for r in rows if r["case"] == c), None)
                             for c in BLOWUPS},
        }  # fmt: skip
    for k in ("gdn_true", "gdn_recipe"):
        diff = col(k) - col("gdn_full")
        g = {"all": float(diff.mean()), "lower_bound": lower_bound(diff, rng),
             "median": float(np.median(diff)), "improved": int((diff > 0).sum())}  # fmt: skip
        if lk.any() and (~lk).any():
            g |= {"leaked": float(diff[lk].mean()), "clean": float(diff[~lk].mean())}
        typical = ~np.isin([r["case"] for r in rows], BLOWUPS)  # §34 S1: typical frames
        g |= {"typical_mean": float(diff[typical].mean()),
              "typical_lower_bound": lower_bound(diff[typical], rng),
              "typical_median": float(np.median(diff[typical])),
              "below_minus_0.5": int((diff < -0.5).sum())}  # fmt: skip  # S3
        summary[f"gain_{k}"] = g
    if field_err:  # D1: E_field mean / p99 (px), averaged over frames
        summary["field_err_px"] = {k: {"mean": float(np.mean([e[0] for e in v])),
                                       "p99": float(np.mean([e[1] for e in v]))}
                                   for k, v in field_err.items()}  # fmt: skip
    if dv_stats:  # §34 arm D: the learned field correction's size (px)
        summary["dv_px"] = {"mean": float(np.mean([v[0] for v in dv_stats])),
                            "p99_mean": float(np.mean([v[1] for v in dv_stats]))}  # fmt: skip
    gap = col("gdn_true") - col("gdn_recipe")  # C3: what step 2 would have to recover
    summary["gap_true_minus_recipe"] = {"all": float(gap.mean()), "median": float(np.median(gap))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
