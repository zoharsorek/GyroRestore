"""019 §32 timing fix, item 4 (committed before output): RecipeNet's pose error under the fixed
operator. Per frame record (FramePatches' centred window, train and val), PoseError's quantity:
mean |sampled coordinate| error (px, 9×9 grid over the crop) of H′(pred) vs H′(true labels), for
three arms: raw gyro (pred = 0, no correction), the warm start (s32-smoke o3 joint_init RecipeNet)
and the dev run (s32-dev last.ckpt RecipeNet). CPU, forward only. Report mean and median per split.

    .venv/bin/python examples/s32_pose_error.py --frames DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s32_landscape import DEV, GYRO  # noqa: E402

from gyrorestore import hprime  # noqa: E402
from gyrorestore.training.config import apply_overrides, load_config  # noqa: E402
from gyrorestore.training.datasets.frames import FramePatches  # noqa: E402
from gyrorestore.training.runners.training_runner import build_lightning_module  # noqa: E402

ARMS = {
    "warm_start": Path(
        "/Volumes/PortableSSD/Zohar Research/benchmarks/s32-smoke/o3/joint_init.ckpt"
    ),
    "dev": DEV / "run/checkpoints/last.ckpt",
}


def error(g, pred, truth) -> float:
    live = hprime.sampled(hprime.poses(g, pred)[0])
    true = hprime.sampled(hprime.poses(g, truth)[0])
    return float((live - true).norm(dim=1).mean())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = apply_overrides(load_config("gyrorestore.training.configs.s32.e2e:dev"),
                          [f"paths.frames={a.frames}", f"paths.gyro={GYRO}"])  # fmt: skip
    nets = {}
    for arm, ckpt in ARMS.items():
        module = build_lightning_module(cfg)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        module.load_state_dict({k: v for k, v in state.items() if k.startswith("model.recipe.")},
                               strict=False)  # fmt: skip
        nets[arm] = module.eval().model
    rows = []
    for split in ("train", "val"):
        ds = FramePatches(str(a.frames), split, GYRO)
        for i in range(len(ds)):
            batch = ds.collate_fn([ds[i]]).to("cpu")
            g, truth = batch.geometry[0], batch.recipe[0].double()
            row = {"split": split, "case": int(batch.case[0]),
                   "raw_gyro": error(g, torch.zeros_like(truth), truth)}  # fmt: skip
            with torch.no_grad():
                for arm, net in nets.items():
                    pred = net.predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)[0]
                    row[arm] = error(g, pred.double(), truth)
            rows.append(row)
            print(json.dumps(row), flush=True)
    summary = {
        split: {arm: {"mean": float(np.mean(v)), "median": float(np.median(v))}
                for arm in ("raw_gyro", *ARMS)
                if (v := [r[arm] for r in rows if r["split"] == split])}
        for split in ("train", "val")
    }  # fmt: skip
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    print("POSE_DONE", flush=True)


if __name__ == "__main__":
    main()
