"""Fit a bounded RGB affine correction on the historical 320-frame readout split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scalar_source import crop_field

from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def fit(inputs, checkpoint):
    model = Restorer(checkpoint)
    ids = json.loads((ROOT / "reproduction/records/readout-split.json").read_text())["train"]
    gram = np.zeros((4, 4))
    cross = np.zeros((4, 3))
    for i in ids:
        for crop in (0, 1):
            with np.load(inputs / f"{i:06}-{crop}.npz") as pair:
                y = torch.from_numpy(pair["y"].astype("f")).permute(2, 0, 1).to("mps")
                g = predict(model.net, y, crop_field(pair["gdn"]).to(y)).clamp(0, 1)
                rgb = g[:, 32:-32:4, 32:-32:4].permute(1, 2, 0).cpu().numpy().reshape(-1, 3)
                target = pair["x"][32:-32:4, 32:-32:4].reshape(-1, 3) / 255
            design = np.column_stack([np.ones(len(rgb)), rgb])
            error = target - rgb
            weight = 1 / max(np.mean(error**2), 1e-4)
            gram += weight * (design.T @ design)
            cross += weight * (design.T @ error)
    ridge = 0.005 * np.maximum(np.diag(gram), gram[0, 0] * 1e-6)
    return np.linalg.solve(gram + np.diag(ridge), cross).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.output.write_text(json.dumps(fit(args.inputs, args.checkpoint)) + "\n")
