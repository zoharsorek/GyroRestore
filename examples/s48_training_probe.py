#!/usr/bin/env python3
"""Descriptive fixed-stride original-training probe; never a checkpoint selector."""

import argparse
import json
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest, native_prediction
from s37_recipe_isolation import initialized_head, save_json, sidecar
from s47_joint_native import field, predict, verified

from gyrorestore.native_adapter import NativePMA
from gyrorestore.training.datasets.frames import FramePatches


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ds = FramePatches(
        str(ROOT / "benchmarks/s32-fast/frames"), "train", str(ROOT / "repo-data/GyroBlur-Synth")
    )
    records = json.loads((args.run / "additional_training.json").read_text())
    selected = [records[int(i * (len(records) - 1) / 15)] for i in range(16)]
    items = []
    for row in selected:
        path = Path(row["path"])
        assert digest(path) == row["sha256"]
        items.append(ds[ds.paths.index(path)])
    rows = []
    for stage in ("field", "image"):
        state = verified(args.run / f"{stage}_last.pt")
        head = initialized_head().to("mps").eval()
        pma = NativePMA(detail=state["config"].get("detail", False)).to("mps").eval()
        head.load_state_dict(state["recipe"])
        pma.load_state_dict(state["pma"])
        for item in items:
            oracle = field(item, native_prediction(item["recipe"]))
            base = field(item, torch.zeros(10))
            f, delta = predict(head, pma, item)
            pred, _ = head.with_scale(
                *(item[k][None].to("mps") for k in ("inputs_h", "sigma_n", "gyro"))
            )
            rows.append(
                {
                    "stage": stage,
                    "case": int(item["case"]),
                    "baseline_mae": float((base - oracle).abs().mean()),
                    "recipe_mae": float((f.cpu() - oracle).abs().mean()),
                    "combined_mae": float(((f + delta).cpu() - oracle).abs().mean()),
                    "recipe_max_abs_sd": float(native_prediction(pred).abs().max()),
                }
            )
    save_json(args.run / "training_probe.json", rows)
    source = args.run / Path(__file__).name
    source.write_bytes(Path(__file__).read_bytes())
    sidecar(source)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
