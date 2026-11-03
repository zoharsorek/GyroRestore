#!/usr/bin/env python3
"""019 §33 pinned eval (auditor M1 a/c, S4). Report only, no tuning.

The 102 val-monitor frames of s32-fast, scored on the §32 masks: the chain's loss mask = inner
256² ∧ valid under the §32 chain RecipeNet's live H′ (its fallback to H when the live support is
empty) ∧ tile mask, rebuilt without the CG and asserted equal (mask_px) to the s32-val-baselines
rows. Every model sees the FULL 720×1280 frame (the published GyroDeblurNet's mode, the §32
gdn_fair reference) and is cropped to the centred 384² window; the windowed runs are reported
beside it.

Arms: identity; gdn_full (GyroDeblurNet B6-fair, full frame = arm B's step 0 in full-frame mode);
gdn_window (the same on the 384² window = arm B's step 0 as trained); with --ckpt the §33 model
full-frame and windowed.

Readings (019 §33, pre-registered): mean clamped PSNR; pooled masked L1; frames with masked L1 >
0.1; the 3 GyroDeblurNet blow-up cases; the paired PSNR gain of the model over gdn_full with a
bootstrap grouped by case (10k, rng 0, one-sided 95 % lower bound); the gain on the 43 leaked vs
59 clean frames (memorisation flag: difference > 0.5 dB with its lower bound > 0); arm A's gate
(≥ 23.55 AND ≥ 23.44 dB); gdn_window − gdn_full (M1a).

    python examples/s33_eval.py --frames DIR --gyro DIR --chain-ckpt CKPT --gdn GDN_PT
        --baselines ROWS_JSONL --out DIR [--ckpt KSET_CKPT --config MODULE:FN]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore import gyrodeblur, hprime, kernel_set
from gyrorestore.benchmark import K
from gyrorestore.operator import valid_mask
from gyrorestore.training.callbacks import encode_display
from gyrorestore.training.configs.s32.e2e import VAL_MONITOR
from gyrorestore.training.datasets.chain import collate
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, crop_homographies, inner_box
from gyrorestore.training.losses.chain import masked_l1

REPORTS = Path(__file__).parents[1] / "reports/s33"
GATE = (23.55, 23.44)  # arm A: chain + 2 dB AND GyroDeblurNet B6-fair − 2 dB (a19918d)
BLOWUPS = (2047, 2235, 1183)
BOX = (168, 448)  # §32 val window (S4)
FLAG_DB, BOOT = 0.5, 10_000


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def psnr(x: torch.Tensor, t: torch.Tensor, m: torch.Tensor) -> float:
    m = m.to(x.dtype).expand_as(x)
    mse = float(((x.clamp(0, 1) - t) ** 2 * m).sum() / m.sum().clamp_min(1))
    return float("inf") if mse == 0 else 10 * np.log10(1 / mse)


def lower_bound(diff: np.ndarray, rng: np.random.Generator) -> float:
    """One-sided 95 % bootstrap lower bound of the mean (one frame per case: grouped = by frame)."""
    idx = rng.integers(0, len(diff), (BOOT, len(diff)))
    return float(np.percentile(diff[idx].mean(1), 5))


def chain_recipe(path: str, dev: torch.device):
    from gyrorestore.recipe_head import RecipeHead

    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    head = RecipeHead()
    head.load_state_dict({k[len("model.recipe.") :]: v for k, v in state.items()
                          if k.startswith("model.recipe.")
                          and not k.startswith("model.recipe.scale.")})  # fmt: skip  # §34 arm C
    return head.to(dev).eval()


def model_from(config: str, ckpt: str, gdn: str, dev: torch.device):
    from gyrorestore.training.factory import import_callable
    from gyrorestore.training.runners.training_runner import build_lightning_module, load_weights

    cfg = import_callable(config)()
    cfg.model.gdn_checkpoint = gdn  # arm B's checkpoint excludes the frozen backbone
    module = build_lightning_module(cfg)
    load_weights(module, torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"],
                 module.checkpoint_excluded)  # fmt: skip
    return module.model.to(dev).eval()


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--frames", "--gyro", "--chain-ckpt", "--gdn", "--baselines", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--ckpt")
    a.add_argument("--config", default="gyrorestore.training.configs.s33.kset:arm_b")
    a.add_argument("--device", default="cuda")
    a.add_argument("--limit", type=int, default=0, help="first N frames (mechanics only)")
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    ref = {r["case"]: r for r in map(json.loads, Path(args.baselines).read_text().splitlines())}
    leaked = set(json.loads((REPORTS / "leaked_val.json").read_text())["leaked"])
    val = FramePatches(args.frames, "val", args.gyro, cases=VAL_MONITOR, field=True)
    stream = hprime.stream(args.gyro)
    recipe = chain_recipe(args.chain_ckpt, dev)
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    model = model_from(args.config, args.ckpt, args.gdn, dev) if args.ckpt else None
    arms = ["identity", "gdn_full", "gdn_window"]
    arms += ["model_full", "model_window"] if model else []
    rows, pooled = [], {k: [0.0, 0.0] for k in arms}
    n = len(val) if not args.limit else args.limit
    with open(out / "rows.jsonl", "w") as fh, torch.no_grad():
        for i in range(n):
            b = collate([val[i]])
            row = val.record(i)
            case = int(b.case[0])
            top, left = (int(v) for v in b.box[0])
            assert (top, left) == BOX, f"case {case}: window {top, left} != §32 {BOX}"
            # §32 mask: the chain RecipeNet's live H′ (no CG), its H fallback, inner box, tiles
            pred = recipe(b.inputs_h.to(dev), b.sigma_n.to(dev), b.gyro.to(dev))[0]
            h, w = hprime.poses(b.geometry[0], pred)
            valid = valid_mask(h.float(), w.float(), (WINDOW, WINDOW))
            if not (valid & (b.light[0, 0] == 0)).any():
                hc = crop_homographies(row["homographies"], left, top).float()
                valid = valid_mask(hc, row["weights"].float(), (WINDOW, WINDOW))
            mask = (valid & inner_box() & b.tile_ok[0])[None, None].to(dev)
            assert float(mask.sum()) == ref[case]["mask_px"], f"case {case}: mask != §32 rows"
            y_full = row["y"].float()[None].to(dev)
            g_full = hprime.geometry(case, int(row["draw"]), row["perturbation"], (0, 0),
                                     len(row["weights"]), *stream, K)  # fmt: skip
            f_full = kernel_set.fair_field(g_full, case, 0, 0, (720, 1280))[None].to(dev)

            def crop(x: torch.Tensor, top: int = top, left: int = left) -> torch.Tensor:
                return x[..., top : top + WINDOW, left : left + WINDOW]

            y, field = b.y.to(dev), b.field.to(dev)
            xs = {"identity": y,
                  "gdn_full": crop(gyrodeblur.predict(gdn, y_full[0], f_full[0])[None]),
                  "gdn_window": gyrodeblur.predict(gdn, y[0], field[0])[None]}  # fmt: skip
            if model:
                args_m = (b.inputs_h.to(dev), b.sigma_n.to(dev), b.gyro.to(dev))
                xs["model_full"] = crop(model(y_full, f_full, [g_full], *args_m)["x_hat"])
                xs["model_window"] = model(y, field, b.geometry, *args_m)["x_hat"]
            t = b.sharp.to(dev)
            rec = {"case": case, "leaked": case in leaked, "mask_px": float(mask.sum())}
            for k, x in xs.items():
                rec[f"{k}_l1"] = float(masked_l1(x, t, mask))
                rec[f"{k}_psnr"] = psnr(x[0], t[0], mask[0])
                pooled[k][0] += float(((x - t).abs() * mask).sum())
                pooled[k][1] += float(mask.sum()) * 3
            rec["gdn_full_vs_s32_db"] = rec["gdn_full_psnr"] - ref[case]["gdn_fair_psnr"]
            rows.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            tiles = [xs[k][0] for k in arms if k != "gdn_window"] + [t[0]]
            Image.fromarray(np.concatenate([encode_display(v) for v in tiles], 1)).save(
                out / "panels" / f"case{case:06d}.png"
            )
            print(f"FRAME {i} case {case}", flush=True)
    rng = np.random.default_rng(0)
    col = lambda k: np.array([r[f"{k}_psnr"] for r in rows])  # noqa: E731
    summary = {"frames": len(rows), "gdn_sha256": sha256(Path(args.gdn)),
               "ckpt": args.ckpt, "ckpt_sha256": sha256(Path(args.ckpt)) if args.ckpt else None,
               "config": args.config if args.ckpt else None, "arms": {},
               "gdn_full_vs_s32_max_abs_db": float(np.abs([r["gdn_full_vs_s32_db"]
                                                           for r in rows]).max())}  # fmt: skip
    for k in arms:
        summary["arms"][k] = {
            "mean_psnr": float(col(k).mean()), "pooled_l1": pooled[k][0] / pooled[k][1],
            "l1_over_0.1": sum(r[f"{k}_l1"] > 0.1 for r in rows),
            "blowup_cases": {c: next((r[f"{k}_psnr"] for r in rows if r["case"] == c), None)
                             for c in BLOWUPS},
        }  # fmt: skip
    summary["window_minus_full_db"] = float((col("gdn_window") - col("gdn_full")).mean())  # M1a
    if model:
        diff = col("model_full") - col("gdn_full")
        lk = np.array([r["leaked"] for r in rows])
        gain = {"all": float(diff.mean()), "lower_bound": lower_bound(diff, rng)}
        if lk.any() and (~lk).any():
            g43, g59 = diff[lk], diff[~lk]
            boot = [rng.choice(g43, len(g43)).mean() - rng.choice(g59, len(g59)).mean()
                    for _ in range(BOOT)]  # fmt: skip
            gain |= {"leaked": float(g43.mean()), "clean": float(g59.mean()),
                     "leaked_minus_clean": float(g43.mean() - g59.mean()),
                     "leaked_minus_clean_lb": float(np.percentile(boot, 5))}  # fmt: skip
            gain["memorisation_flag"] = (gain["leaked_minus_clean"] > FLAG_DB
                                         and gain["leaked_minus_clean_lb"] > 0)  # fmt: skip
        summary["gain_over_gdn_full"] = gain
        mean = summary["arms"]["model_full"]["mean_psnr"]
        summary["arm_a_gate"] = {"thresholds": GATE, "pass": mean >= max(GATE), "mean": mean}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
