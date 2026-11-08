#!/usr/bin/env python3
"""Fixed-endpoint PMA-only removal ablation; no training or checkpoint selection."""

import argparse
import json
from pathlib import Path

import torch
from s36_mps_feasibility import GDN, ROOT
from s37_recipe_isolation import initialized_head, save_json, sidecar
from s47_joint_native import field, image_loss, predict, verified

from gyrorestore import gyrodeblur
from gyrorestore.native_adapter import NativePMA


class ZeroRecipe(torch.nn.Module):
    def with_scale(self, inputs, sigma_n, gyro):
        return inputs.new_zeros(len(inputs), 10), inputs.new_zeros(len(inputs))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((args.run / "config.json").read_text())
    source = ROOT / "benchmarks/s45-broader-pilot-canonical"
    dev = [item for c in cfg["dev_cases"] for item in verified(source / f"case-{c}.pt")]
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    rows = []
    for stage in ("field", "image"):
        state = verified(args.run / f"{stage}_last.pt")
        head = initialized_head().to("mps").eval()
        pma = NativePMA(detail=state["config"].get("detail", False)).to("mps").eval()
        head.load_state_dict(state["recipe"])
        pma.load_state_dict(state["pma"])
        for item in dev:
            base = field(item, torch.zeros(10))
            f0, delta0 = predict(ZeroRecipe(), pma, item)
            f, delta = predict(head, pma, item)
            torch.testing.assert_close(f0.cpu(), base, atol=0, rtol=0)
            _, x, mask = image_loss(backbone, item, f0 + delta0)
            mse = ((x.clamp(0, 1) - item["sharp"][None]).square() * mask).sum() / (3 * mask.sum())
            rows.append(
                {
                    "stage": stage,
                    "case": int(item["case"]),
                    "pma_only_psnr": float(-10 * mse.log10()),
                    "recipe_field_change_mae": float((f.cpu() - base).abs().mean()),
                    "pma_residual_mae": float(delta.abs().mean()),
                    "pma_saturation_fraction": float((delta.abs() > 0.99).float().mean()),
                }
            )
    save_json(args.run / "attribution.json", rows)
    path = args.run / ("executed_" + Path(__file__).name)
    path.write_bytes(Path(__file__).read_bytes())
    sidecar(path)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
