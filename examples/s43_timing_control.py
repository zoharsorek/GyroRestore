#!/usr/bin/env python3
"""§43 isolated timing supervision on the §40 augmented pairs."""

import argparse
import copy
import json
from pathlib import Path

import torch
from s36_mps_feasibility import GDN, ROOT, digest, forward
from s37_recipe_isolation import evaluate, initialized_head, order, save_json, sidecar
from s41_component_ablation import SelectedOutputs, load_samples

from gyrorestore import gyrodeblur

CONFIG = {"steps": 32000, "lr": 5e-4, "clip": 1.0, "threads": 4, "order_seed": 3702}


def timing_loss(pred, target):
    return (pred[:, 0] - target[:, 0]).square().mean()


@torch.no_grad()
def training_mse(head, items):
    return sum(
        float(timing_loss(forward(head, None, it, "cpu", "cpu")["pred"], it["recipe"][None]))
        for it in items
    ) / len(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source = ROOT / "benchmarks/s40-multi-corruption"
    samples = load_samples(source)
    extra = ROOT / "benchmarks/s42-record-transfer"
    selection = json.loads((extra / "selection.json").read_text())["records"]
    samples["additional"] = []
    for row in selection:
        path = extra / f"case-{row['case']}.pt"
        assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
        samples["additional"].append(torch.load(path, weights_only=False))
    save_json(
        args.out / "config.json",
        CONFIG | {"source": str(source), "additional": str(extra), "gdn_sha256": digest(GDN)},
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("s41_component_ablation.py"),
        Path(__file__).with_name("s37_recipe_isolation.py"),
        Path(__file__).with_name("s36_mps_feasibility.py"),
        Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
    ):
        dest = args.out / path.name
        dest.write_bytes(path.read_bytes())
        sidecar(dest)
    initial = initialized_head().eval()
    head = copy.deepcopy(initial).train()
    optimizer = torch.optim.Adam(head.parameters(), lr=CONFIG["lr"])
    path = args.out / "steps.jsonl"
    with path.open("w") as fh:
        for step, i in enumerate(order(len(samples["multi"]), CONFIG["steps"])):
            item = samples["multi"][i]
            optimizer.zero_grad(set_to_none=True)
            result = forward(head, None, item, "cpu", "cpu")
            loss = timing_loss(result["pred"], item["recipe"][None])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), CONFIG["clip"])
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise ValueError("Nonfinite loss/gradient")
            optimizer.step()
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "case": int(item["case"]),
                        "timing_mse": float(loss.detach()),
                        "gradient_norm": float(norm),
                    }
                )
                + "\n"
            )
            if (step + 1) % 4000 == 0:
                fh.flush()
                print(f"TRAIN timing {step + 1}/32000", flush=True)
    sidecar(path)
    path = args.out / "timing_last.pt"
    torch.save(
        {"state_dict": head.state_dict(), "optimizer": optimizer.state_dict(), "config": CONFIG},
        path,
    )
    sidecar(path)
    head.eval()
    original_mse = training_mse(initial, samples["multi"])
    final_mse = training_mse(head, samples["multi"])
    save_json(
        args.out / "training.json",
        {
            "initial": original_mse,
            "final": final_mse,
            "ratio": final_mse / original_mse,
            "passes": final_mse <= 0.1 * original_mse,
        },
    )
    multi = copy.deepcopy(initial)
    checkpoint = source / "multi_last.pt"
    assert (
        digest(checkpoint)
        == checkpoint.with_name(checkpoint.name + ".sha256").read_text().split()[0]
    )
    multi.load_state_dict(torch.load(checkpoint, weights_only=False)["state_dict"])
    heads = {
        "initial_timing": SelectedOutputs(initial, (0,)),
        "full": multi,
        "masked_timing": SelectedOutputs(multi, (0,)),
        "trained_timing": SelectedOutputs(head, (0,)),
    }
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
    summary = {}
    for split in ("fit", "fresh", "additional"):
        rows = evaluate(backbone, heads, samples[split], split, args.out)
        summary[split] = {}
        for arm in ("initial_timing", "zero", "oracle", "full", "masked_timing", "trained_timing"):
            subset = [r for r in rows if r["arm"] == arm]
            summary[split][arm] = {
                key: sum(r[key] for r in subset) / len(subset)
                for key in ("parameter_mse", "field_mae_px", "psnr", "image_l1")
            }
            summary[split][arm]["timing_mse"] = sum(
                r["parameter_error_sd"][0] ** 2 for r in subset
            ) / len(subset)
    summary["development_gate"] = all(
        summary[split]["trained_timing"]["timing_mse"] < summary[split][ref]["timing_mse"]
        and summary[split]["trained_timing"]["field_mae_px"] < summary[split][ref]["field_mae_px"]
        and summary[split]["trained_timing"]["psnr"] > summary[split][ref]["psnr"]
        for split in ("fresh", "additional")
        for ref in ("zero", "masked_timing")
    )
    save_json(args.out / "summary.json", summary)
    assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
    save_json(args.out / "status.json", {"complete": True, "backbone_unchanged": True})


if __name__ == "__main__":
    main()
