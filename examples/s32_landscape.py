"""019 §32 diagnostic: why the (σ, c) predictor stays at its init (dev loop, MPS, 100 steps).
Committed before output. CPU only; the dev frames and the dev run's last checkpoint (RecipeNet,
refiner); the predictor is bypassed by fixed (log σ, log c). Mechanics/diagnosis only: nothing here
feeds init, ranges or VAL_FRAMES.

(1) gradient: per patch, autograd d(loss)/d(log σ, log c) at init vs central finite differences
    (h = 0.05), loss on x̂ (refiner on) and z1 (refiner off). Reading: rel Δ > 0.2 on a patch whose
    |FD| is above the float32 noise (FD at h and h/2 disagree by < 20 %) = a gradient-path bug.
(2) landscape: masked image L1 on the grid σ ∈ {15, 25, 50, 100} × c ∈ {0.1, 0.35, 1}, for s1, z1,
    x̂, plus the blurred y, per patch. Reading: the init cell (25, 0.35) vs the best cell of the
    mean, the per-patch best cells, and the share of patches whose grads agree in sign.

(3) --truth (exact-operator check, committed before output): the same patches and grid, H′ built
    from the true correction (RecipeNet's output replaced by the record's recipe labels: the
    true-corrected H′, the gyro model's best operator). Reading: best mean s1 L1 vs y's L1. If the
    truth s1 gains ≥ 3× the live-H′ gain (live: 0.0964 → 0.0936), the operator's accuracy is the
    bottleneck; if the gain stays < 1.5×, the noise / regularisation regime (or the homography
    model vs the real frame-averaged blur) is.

    .venv/bin/python examples/s32_landscape.py --out DIR [--train 16 --val 8] [--truth] [--frames D]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from gyrorestore.training.config import apply_overrides, load_config
from gyrorestore.training.datasets.frames import FramePatches
from gyrorestore.training.losses.chain import masked_l1
from gyrorestore.training.runners.training_runner import build_lightning_module, load_weights

DEV = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s32-dev")
GYRO = "/Users/zoharsorek/thesis/repo/data/GyroBlur-Synth"
SIGMAS, CS, INIT, H = (15.0, 25.0, 50.0, 100.0), (0.1, 0.35, 1.0), (25.0, 0.35), 0.05


def losses(module, batch, log_sigma, log_c):
    """Per-field masked L1 for one patch at fixed (log σ ×1/255, log c)."""
    m, kept = module.model, {}
    m.predict_params = lambda *a, **k: (log_sigma.view(1), log_c.view(1))
    restore = type(m).restore_batch

    def capture(*args, **kwargs):  # keep s1, which outputs() does not return
        z1, kept["s1"], r1 = restore(m, *args, **kwargs)
        return z1, kept["s1"], r1

    m.restore_batch = capture
    out = module.outputs(batch)
    mask = out["loss_mask"].float()
    fields = {"s1": kept["s1"], "z1": out["z1"], "x_hat": out["x_hat"], "y": batch.y}
    return {k: masked_l1(v, batch.sharp, mask) for k, v in fields.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=16)
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--frames", type=Path, default=DEV / "frames", help="frame records")
    p.add_argument("--truth", action="store_true", help="H′ from the true recipe labels")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = apply_overrides(load_config("gyrorestore.training.configs.s32.e2e:dev"),
                          [f"paths.frames={a.frames}", f"paths.gyro={GYRO}"])  # fmt: skip
    module = build_lightning_module(cfg)
    state = torch.load(DEV / "run/checkpoints/last.ckpt", map_location="cpu", weights_only=False)
    load_weights(module, state["state_dict"], ("model.drunet.",))  # frozen, not saved
    module.eval()
    if a.truth:  # the recipe that builds H′ (and feeds the bypassed predictor) = the labels
        module.model.predict_recipe = lambda *_: truth[0]
    train = FramePatches(str(a.frames), "train", GYRO)
    val = FramePatches(str(a.frames), "val", GYRO)
    items = [("train", train, (i % len(train), 1000 + i)) for i in range(a.train)]
    items += [("val", val, i) for i in range(min(a.val, len(val)))]
    rows = []
    for split, ds, index in items:
        batch = ds.collate_fn([ds[index]]).to("cpu")
        truth = [batch.recipe]
        row = {"split": split, "case": int(batch.case[0]), "psf": float(batch.psf_mean[0])}

        def at(sigma, c, grad=False, batch=batch):
            ls = torch.tensor(math.log(sigma), requires_grad=grad)
            lc = torch.tensor(math.log(c), requires_grad=grad)
            with torch.set_grad_enabled(grad):
                return ls, lc, losses(module, batch, ls, lc)

        ls, lc, out = at(*INIT, grad=True)
        for key in ("z1", "x_hat"):
            g = torch.autograd.grad(out[key], (ls, lc), retain_graph=key == "z1")
            row[f"grad_{key}"] = [float(v) for v in g]
        for name, axis in (("sigma", 0), ("c", 1)):
            for h in (H, H / 2):
                vals = []
                for sgn in (1, -1):
                    pt = [math.log(INIT[0]), math.log(INIT[1])]
                    pt[axis] += sgn * h
                    with torch.no_grad():
                        vals.append(at(math.exp(pt[0]), math.exp(pt[1]))[2])
                for key in ("z1", "x_hat"):
                    fd = float(vals[0][key] - vals[1][key]) / (2 * h)
                    row.setdefault(f"fd_{key}_{name}", []).append(fd)
        grid = {}
        for sigma, c in itertools.product(SIGMAS, CS):
            with torch.no_grad():
                out = at(sigma, c)[2]
            grid[f"{sigma:g},{c:g}"] = {k: float(v) for k, v in out.items()}
        row["grid"] = grid
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "grid"}), flush=True)
        (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("LANDSCAPE_DONE", flush=True)


if __name__ == "__main__":
    main()
