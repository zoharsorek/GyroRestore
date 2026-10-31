"""019 §32 diagnostic, check A (committed before output): is the solve limited by the forward model
(the gyro homography operator vs S's real frame-averaged blur) or by the noise? CPU; the same
24 patches, model and grid as s32_landscape.py, H′ from the true recipe labels throughout.

Per patch, on the loss region (inner 256² box ∧ live support ∧ ¬light):
  y_clean = rsblur.synthesize(avg_blur (+ the drawn object), noise=False): the noise-free real blur
  e_model = y_clean − H′_true x_gt,  e_noise = y − y_clean   (RMS of each, and RMS(e_model) on the
            top 20 % / bottom 50 % of |∇ H′_true x_gt| (edges / flat))
Grid (σ × c as s32_landscape) on four observations — real blur ± noise × model blur ± noise:
  y (real + noise; = the --truth run), y_clean (real, no noise),
  y_syn = H′_true x_gt + e_noise (model blur + the same noise realisation), H′_true x_gt (model).
Reading (on the 24-patch means, best grid cell per observation; "gain" = L1(y) − best s1 L1):
  - model blur + noise sharpens (best z1 ≤ 0.9 × the real-blur best z1) → forward mismatch is the
    bottleneck; then e_model edge vs flat says where (geometry / interpolation vs radiometric).
  - model blur + noise ≈ real blur + noise (within 0.9×), but y_clean sharpens → the noise is.
  - neither sharpens → the 1-stage solve + 1 DRUNet pass is the limit at this blur length.
  - RMS(e_model) vs the frame's σ_n: > 1 = the model error exceeds the sensor noise.

    .venv/bin/python examples/s32_forward_check.py --out DIR [--train 16 --val 8] [--frames D]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from s32_landscape import CS, DEV, GYRO, SIGMAS, losses  # noqa: E402

from gyrorestore import hprime, perturb, rsblur  # noqa: E402
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
from gyrorestore.training.config import apply_overrides, load_config  # noqa: E402
from gyrorestore.training.datasets.frames import WINDOW, FramePatches, inner_box  # noqa: E402
from gyrorestore.training.runners.training_runner import (  # noqa: E402
    build_lightning_module,
    load_weights,
)


def rms(x: torch.Tensor, m: torch.Tensor) -> float:
    return float(((x**2) * m).sum() / (m.sum() * x.shape[0]).clamp_min(1)) ** 0.5


def clean_window(row: dict, mats, top: int, left: int) -> torch.Tensor:
    """The noise-free observation of the record's frame, cropped to the window (3×S×S)."""
    p = perturb.Perturbation(**row["perturbation"])
    case = int(row["case"])
    from PIL import Image

    image = Image.open(r27.ROOT / f"train/sat_mask/{case:06d}.png").convert("RGB")
    mask = torch.from_numpy(np.array(image, np.float32) / 255)
    draw = rsblur.sample(np.random.default_rng(case))  # r27.world's draw
    clean = rsblur.synthesize(r27.read_clean(case, p), mask, draw, mats, noise=False)
    return clean.permute(2, 0, 1)[:, top : top + WINDOW, left : left + WINDOW]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--frames", type=Path, default=DEV / "frames", help="frame records")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = apply_overrides(load_config("gyrorestore.training.configs.s32.e2e:dev"),
                          [f"paths.frames={a.frames}", f"paths.gyro={GYRO}"])  # fmt: skip
    module = build_lightning_module(cfg)
    state = torch.load(DEV / "run/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    load_weights(module, state["state_dict"], ("model.drunet.",))  # frozen, not saved
    module.eval()
    truth: list = []
    module.model.predict_recipe = lambda *_: truth[0]
    mats = rsblur.matrices()
    train = FramePatches(str(a.frames), "train", GYRO)
    val = FramePatches(str(a.frames), "val", GYRO)
    items = [("train", train, (i % len(train), 1000 + i)) for i in range(a.train)]
    items += [("val", val, i) for i in range(min(a.val, len(val)))]
    rows = []
    for split, ds, index in items:
        batch = ds.collate_fn([ds[index]]).to("cpu")
        truth[:] = [batch.recipe]
        i = index[0] if isinstance(index, tuple) else index
        row_rec = ds.record(i)
        top, left = (int(v) for v in batch.box[0])
        h, w = hprime.poses(batch.geometry[0], batch.recipe[0])
        h, w = h.float(), w.float()
        valid = valid_mask(h, w, (WINDOW, WINDOW))
        op = MotionBlur(h, w, (WINDOW, WINDOW), mask=valid)
        x_gt, y = batch.sharp[0], batch.y[0]
        model = op.forward(x_gt)
        y_clean = clean_window(row_rec, mats, top, left).to(y)
        noise = y - y_clean
        region = (valid & ~batch.light[0, 0].bool() & inner_box()).float()[None]
        dx = (model[:, :, 1:] - model[:, :, :-1]).abs().sum(0)[:-1]
        dy = (model[:, 1:] - model[:, :-1]).abs().sum(0)[:, :-1]
        grad = dx + dy  # |∇ H′_true x_gt|, (S−1)²
        g = torch.nn.functional.pad(grad, (0, 1, 0, 1))
        sel = g[region[0] > 0]
        hi, lo = sel.quantile(0.8), sel.quantile(0.5)
        e_model = y_clean - model
        row = {
            "split": split, "case": int(batch.case[0]), "psf": float(batch.psf_mean[0]),
            "sigma_n": float(batch.sigma_n[0]), "rms_e_model": rms(e_model, region),
            "rms_e_noise": rms(noise, region),
            "rms_e_model_edges": rms(e_model, region * (g >= hi).float()[None]),
            "rms_e_model_flat": rms(e_model, region * (g <= lo).float()[None]),
            "mean_e_model": float((e_model * region).sum() / (region.sum() * 3)),
        }  # fmt: skip
        grids = {}
        for name, obs in (("real_noisy", y), ("real_clean", y_clean),
                          ("model_noisy", model + noise), ("model_clean", model)):  # fmt: skip
            batch.y = obs[None].contiguous()
            grid = {}
            for sigma, c in itertools.product(SIGMAS, CS):
                ls, lc = torch.tensor(math.log(sigma)), torch.tensor(math.log(c))
                with torch.no_grad():
                    grid[f"{sigma:g},{c:g}"] = {
                        k: float(v) for k, v in losses(module, batch, ls, lc).items()
                    }
            grids[name] = grid
        row["grids"] = grids
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "grids"}), flush=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("FORWARD_DONE", flush=True)


if __name__ == "__main__":
    main()
