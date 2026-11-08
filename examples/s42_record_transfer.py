#!/usr/bin/env python3
"""§42 additional-record development probe; no independent scene-generalization claim."""

import argparse
import copy
import json
import random
from pathlib import Path

import torch
from s36_mps_feasibility import ACTIVE, GDN, ROOT, digest
from s37_recipe_isolation import evaluate, fresh_item, initialized_head, save_json, sidecar
from s40_multi_corruption import draw_parameters
from s41_component_ablation import SelectedOutputs

from gyrorestore import gyrodeblur, perturb
from gyrorestore.recipe_head import FIELDS
from gyrorestore.training.datasets.frames import FramePatches


def select_records(ds, scenes, excluded):
    starts = ds.stream[0]
    used_scenes = {scenes[str(c)] for c in excluded}
    used_starts = {int(starts[c - 1]) for c in excluded}
    candidates = list(range(len(ds)))
    random.Random(4201).shuffle(candidates)
    selected = []
    for i in candidates:
        row = ds.record(i)
        case = int(row["case"])
        scene, start = scenes[str(case)], int(starts[case - 1])
        if row["perturbation"]["ois"] != 1 or scene in used_scenes or start in used_starts:
            continue
        selected.append(i)
        used_scenes.add(scene)
        used_starts.add(start)
        if len(selected) == 8:
            return selected
    raise ValueError(f"Only {len(selected)} eligible records; no relaxed fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source = ROOT / "benchmarks/s40-multi-corruption"
    manifest = json.loads((source / "manifest.json").read_text())
    excluded = sorted({row["case"] for row in manifest})
    scene_path = Path(__file__).parents[1] / "reports/s33/scenes.json"
    scenes = json.loads(scene_path.read_text())["scene"]
    ds = FramePatches(
        str(ROOT / "benchmarks/s32-fast/frames"), "train", str(ROOT / "repo-data/GyroBlur-Synth")
    )
    indices = select_records(ds, scenes, excluded)
    selection = [
        {
            "case": int(ds.record(i)["case"]),
            "path": str(ds.paths[i]),
            "sha256": digest(ds.paths[i]),
            "component": scenes[str(int(ds.record(i)["case"]))],
        }
        for i in indices
    ]
    save_json(
        args.out / "selection.json",
        {
            "excluded": excluded,
            "records": selection,
            "scene_manifest_sha256": digest(scene_path),
            "seed": 4201,
        },
    )
    checkpoint = source / "multi_last.pt"
    assert (
        digest(checkpoint)
        == checkpoint.with_name(checkpoint.name + ".sha256").read_text().split()[0]
    )
    save_json(
        args.out / "config.json",
        {"checkpoint_sha256": digest(checkpoint), "gdn_sha256": digest(GDN)},
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("s40_multi_corruption.py"),
        Path(__file__).with_name("s41_component_ablation.py"),
        Path(__file__).with_name("s37_recipe_isolation.py"),
        Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
    ):
        dest = args.out / path.name
        dest.write_bytes(path.read_bytes())
        sidecar(dest)
    samples, details = [], []
    for i in indices:
        item, row = ds[i], ds.record(i)
        case = int(item["case"])
        p = draw_parameters(perturb.Perturbation(**row["perturbation"]), case, "s42fresh", 0)
        new, detail = fresh_item(item, row, ds.stream, p)
        samples.append(new)
        details.append(detail)
        path = args.out / f"case-{case}.pt"
        torch.save(new, path)
        sidecar(path)
        save_json(args.out / "preparation.json", details)
        print(f"PREP {len(samples)}/8 case={case}", flush=True)
    initial = initialized_head().eval()
    multi = copy.deepcopy(initial)
    multi.load_state_dict(torch.load(checkpoint, weights_only=False)["state_dict"])
    heads = {
        "initial": initial,
        "full": multi,
        "timing": SelectedOutputs(multi, (0,)),
        "bias_alignment": SelectedOutputs(multi, ACTIVE[1:]),
    }
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
    rows = evaluate(backbone, heads, samples, "additional", args.out)
    summary = {}
    for arm in ("initial", "zero", "oracle", "full", "timing", "bias_alignment"):
        subset = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            key: sum(r[key] for r in subset) / len(subset)
            for key in ("parameter_mse", "field_mae_px", "psnr", "image_l1")
        }
        errors = torch.tensor([r["parameter_error_sd"] for r in subset]).double()
        summary[arm]["per_field_mse"] = dict(
            zip([FIELDS[i] for i in ACTIVE], errors.square().mean(0).tolist(), strict=True)
        )
    summary["development_gate"] = {
        arm: all(
            summary[arm]["field_mae_px"] < summary[ref]["field_mae_px"]
            and summary[arm]["psnr"] > summary[ref]["psnr"]
            for ref in ("initial", "zero")
        )
        for arm in ("full", "timing")
    }
    save_json(args.out / "summary.json", summary)
    assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
    save_json(args.out / "status.json", {"complete": True, "backbone_unchanged": True})


if __name__ == "__main__":
    main()
