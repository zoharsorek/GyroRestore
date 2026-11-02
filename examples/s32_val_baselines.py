#!/usr/bin/env python3
"""019 §32 val baselines (user, 2 Nov: "run GyroDeblurNet on the same figures"; plan approved by the
auditor with 8 conditions). Eval only, report only, no tuning: the 102 val-monitor frames at the
run's own windows (FramePatches val: the fixed centred 384² window), the e2e:fast config as run,
scored with the chain's OWN masks and masked_l1.

Arms (one pass, every arm scored on the same masks: the chain's loss mask = inner 256² ∧ live
valid ∧ tile mask, and its untiled area mask):
  chain      the run's step-500 checkpoint (s32-fast/run_resume best = last), module.outputs().
  identity   the blurred window y itself (doing nothing).
  true_op    the chain with ONLY H replaced: the record's true crop homographies (batch.ops,
             batch.support, batch.valid) instead of RecipeNet's live H′; σ and c exactly as the
             run's predictor produced them (fed by RecipeNet's live recipe).
  gdn_fair   GyroDeblurNet (published gdn_synth_epoch300.pt, sha-checked by load_network) on the
             FULL 720×1280 frame y, cropped to the window. Its field is B6-fair: built from the
             same corrupted gyro the chain's raw H′ is built from (hprime's doc: r27.model_rates
             at r27.shifted_rates' times → s_fair_eval.fair_field's supplement noise), never the
             truth recipe.
  gdn_clean  context row only: GyroDeblurNet with the clean gyro field (its ceiling; what the
             fair-input rule costs it).
Image space: record y, sharp and GyroDeblurNet's input and output are all the GyroBlur-Synth
PNG convention (linear RGB, PNG value / 255; rsblur's doc), so no conversion: identity map
(not asserted). crop(full-frame y, box) == the loader's window y is asserted bit for bit.
L1 is unclamped (as the run's loss; GyroDeblurNet's own output may be clamped, which can only
favour it); PSNR is on clamp(0, 1) over the masked pixels.
Pooling: "lightning" = the run's epoch value (per-batch masked_l1 weighted by batch size; the
sanity check aborts unless the chain reproduces val image_l1 0.068624 within 1e-4); "pooled" =
every masked pixel of the 102 frames at once (the reading's number); per-frame means beside.
Caveat (written to summary.json): dev, synthetic, our generator; the clean frames are S-train
sources GyroDeblurNet trained on, so this may favour GyroDeblurNet; not the S-test.
Reading: pre-registered in docs/019-hypernet-draft.md before the run.

    python examples/s32_val_baselines.py --frames DIR --gyro DIR --ckpt LAST --gdn GDN_PT --out DIR
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import lightning as L
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from s_fair_eval import SHAPE, fair_field, stream  # noqa: E402

from gyrorestore import gyrodeblur, perturb  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402
from gyrorestore.training.callbacks import encode_display  # noqa: E402
from gyrorestore.training.config import apply_overrides, load_config  # noqa: E402
from gyrorestore.training.dataloaders import build_dataloaders  # noqa: E402
from gyrorestore.training.datasets import build_datasets  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW  # noqa: E402
from gyrorestore.training.losses.chain import masked_l1  # noqa: E402
from gyrorestore.training.runners.training_runner import (  # noqa: E402
    build_lightning_module,
    load_weights,
)

CONFIG, RUN_L1, TOL = "gyrorestore.training.configs.s32.e2e:fast", 0.068624, 1e-4
ARMS = ("chain", "identity", "true_op", "gdn_fair", "gdn_clean")
PANEL = (82, 115, 211, 276, 335, 369, 404, 449, 517, 529, 531, 556, 564, 620, 649, 691)
CAVEAT = ("dev, synthetic, our generator; the clean frames are S-train sources GyroDeblurNet "
          "trained on, so this may favour GyroDeblurNet; not the S-test")  # fmt: skip


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gdn_fields(row: dict, starts, st) -> tuple[np.ndarray, np.ndarray]:
    """(fair, clean) released-format field vectors for one record."""
    case, draw = int(row["case"]), int(row["draw"])
    p = perturb.Perturbation(**row["perturbation"])
    s = starts[case - 1]
    t_ns, rates = r27.shifted_rates(st, s, p.t_d)
    fair, _, _ = fair_field(case, t_ns, r27.model_rates(rates, p, case, draw))
    clean = generate(st[0][s : s + 11], st[1][s : s + 11], K, SHAPE).vectors
    return fair, clean


def psnr(x: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask.to(x.dtype).expand_as(x)
    mse = float(((x.clamp(0, 1) - target) ** 2 * m).sum() / m.sum().clamp_min(1))
    return float("inf") if mse == 0 else 10 * np.log10(1 / mse)


def main() -> None:
    a = argparse.ArgumentParser()
    for k in ("--frames", "--gyro", "--ckpt", "--gdn", "--out"):
        a.add_argument(k, required=True)
    a.add_argument("--device", default="cuda")
    a.add_argument("--limit", type=int, default=0, help="first N batches (mechanics only)")
    a.add_argument("--batch", type=int, default=0, help="val batch size (mechanics only)")
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    L.seed_everything(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    overrides = [f"paths.frames={args.frames}", f"paths.gyro={args.gyro}"]
    overrides += [f"data.val.batch_size={args.batch}"] if args.batch else []
    cfg = apply_overrides(load_config(CONFIG), overrides)
    module = build_lightning_module(cfg)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    load_weights(module, state["state_dict"], module.checkpoint_excluded)
    module = module.to(dev).eval()
    sets = build_datasets(cfg)
    loader = build_dataloaders({"val": sets["val"]}, cfg.data, 0)["val"]
    val = sets["val"]
    by_case = {int(val.record_at(p)["case"]): p for p in val.paths}
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    starts, st = stream(Path(args.gyro))
    acc = {arm: {"lw": 0.0, "lw_u": 0.0, "num": 0.0, "den": 0.0, "num_u": 0.0, "den_u": 0.0}
           for arm in ARMS}  # fmt: skip
    seen, tick = 0, time.perf_counter()
    with open(out / "rows.jsonl", "w") as rows, torch.no_grad():
        for b, batch in enumerate(loader):
            if args.limit and b >= args.limit:
                break
            batch = batch.to(dev)
            module.model.cg_stats.clear()
            o = module.outputs(batch)
            m = module.model
            log_s, log_c = o["params_h"]
            z, s1, r1 = m.restore_batch(batch.y, batch.ops, batch.support, batch.sigma_n, log_s,
                                        log_c, batch.sigma_u_q, module.cg_steps)  # fmt: skip
            xs = {"chain": o["x_hat"], "identity": batch.y,
                  "true_op": m.refine(s1, z, r1, batch.light, batch.valid)}  # fmt: skip
            fair, clean = [], []
            for i in range(len(batch)):
                row = val.record_at(by_case[int(batch.case[i])])
                top, left = (int(v) for v in batch.box[i])
                y = row["y"].float()
                assert torch.equal(y[:, top : top + WINDOW, left : left + WINDOW].to(dev),
                                   batch.y[i]), "full-frame crop != loader window"  # fmt: skip
                for field, dst in zip(gdn_fields(row, starts, st), (fair, clean), strict=True):
                    f = torch.from_numpy(field).permute(2, 0, 1).float().contiguous().to(dev)
                    full = gyrodeblur.predict(gdn, y.to(dev), f)
                    dst.append(full[:, top : top + WINDOW, left : left + WINDOW])
            xs["gdn_fair"], xs["gdn_clean"] = torch.stack(fair), torch.stack(clean)
            lm, am, t = o["loss_mask"].float(), o["area_mask"].float(), batch.sharp
            n = len(batch)
            for arm, x in xs.items():
                c = acc[arm]
                c["lw"] += float(masked_l1(x, t, lm)) * n
                c["lw_u"] += float(masked_l1(x, t, am)) * n
                c["num"] += float(((x - t).abs() * lm).sum())
                c["den"] += float(lm.sum()) * 3
                c["num_u"] += float(((x - t).abs() * am).sum())
                c["den_u"] += float(am.sum()) * 3
            for i in range(n):
                case = int(batch.case[i])
                rec = {"case": case, "box": batch.box[i].tolist(),
                       "mask_px": float(lm[i].sum()), "area_px": float(am[i].sum())}  # fmt: skip
                for arm, x in xs.items():
                    rec[f"{arm}_l1"] = float(masked_l1(x[i : i + 1], t[i : i + 1], lm[i : i + 1]))
                    rec[f"{arm}_l1_untiled"] = float(
                        masked_l1(x[i : i + 1], t[i : i + 1], am[i : i + 1])
                    )
                    rec[f"{arm}_psnr"] = psnr(x[i], t[i], lm[i])
                rows.write(json.dumps(rec) + "\n")
                if case in PANEL:
                    keys = ("identity", "chain", "true_op", "gdn_fair")
                    tiles = [xs[k][i] for k in keys] + [t[i]]
                    Image.fromarray(np.concatenate([encode_display(v) for v in tiles], 1)).save(
                        out / "panels" / f"case{case:06d}.png"
                    )
            rows.flush()
            seen += n
            print(f"BATCH {b} frames {seen} {time.perf_counter() - tick:.0f}s", flush=True)
    summary = {"frames": seen, "ckpt": args.ckpt, "ckpt_sha256": sha256(Path(args.ckpt)),
               "gdn_sha256": sha256(Path(args.gdn)), "caveat": CAVEAT, "arms": {}}  # fmt: skip
    for arm, c in acc.items():
        summary["arms"][arm] = {
            "lightning_l1": c["lw"] / seen,
            "lightning_l1_untiled": c["lw_u"] / seen,
            "pooled_l1": c["num"] / c["den"],
            "pooled_l1_untiled": c["num_u"] / c["den_u"],
        }
    drift = summary["arms"]["chain"]["lightning_l1"] - RUN_L1
    summary["sanity"] = {"run_val_image_l1": RUN_L1, "drift": drift, "ok": abs(drift) <= TOL}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)
    if not args.limit and not summary["sanity"]["ok"]:
        print("ABORT: the chain does not reproduce the run's val image_l1", flush=True)
        sys.exit(1)
    print("BASELINES_DONE", flush=True)


if __name__ == "__main__":
    main()
