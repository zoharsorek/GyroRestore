#!/usr/bin/env python3
"""§46 preserve CPU support semantics across preprocessing devices."""

import argparse
import json
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import fresh_item, save_json, sidecar
from s40_multi_corruption import draw_parameters
from s44_compute_smoke import preprocessing_metrics, preprocessing_passes

from gyrorestore import perturb
from gyrorestore.training.datasets.frames import FramePatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError("Native MPS required")
    source = ROOT / "benchmarks/s45-broader-pilot/selection.json"
    selection = json.loads(source.read_text())
    records = {r["case"]: r for r in selection["records"]}
    ds = FramePatches(
        str(ROOT / "benchmarks/s32-fast/frames"), "train", str(ROOT / "repo-data/GyroBlur-Synth")
    )
    save_json(
        args.out / "config.json",
        {"selection_sha256": digest(source), "cases": selection["added"][:3]},
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("s37_recipe_isolation.py"),
        Path(__file__).with_name("s44_compute_smoke.py"),
        Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
    ):
        dest = args.out / path.name
        dest.write_bytes(path.read_bytes())
        sidecar(dest)
    report = []
    for case in selection["added"][:3]:
        entry = records[case]
        path = Path(entry["path"])
        assert digest(path) == entry["sha256"]
        i = ds.paths.index(path)
        item, row = ds[i], ds.record(i)
        p = draw_parameters(perturb.Perturbation(**row["perturbation"]), case, "s45train", 0)
        cpu, _ = fresh_item(item, row, ds.stream, p, device="cpu")
        canonical, _ = fresh_item(item, row, ds.stream, p, device="mps", canonical_support=True)
        metrics = preprocessing_metrics(canonical, cpu)
        result = {"case": case, "canonical": metrics, "passes": preprocessing_passes(metrics)}
        if case == 451:
            native, _ = fresh_item(item, row, ds.stream, p, device="mps")
            result["native"] = preprocessing_metrics(native, cpu)
            result["native_mask_differing_cells"] = int(
                (native["inputs_h"][7:] != cpu["inputs_h"][7:]).sum()
            )
        report.append(result)
        save_json(args.out / "summary.json", report)
        print(json.dumps(result), flush=True)
    if not all(r["passes"] for r in report):
        raise RuntimeError("Canonical support did not pass all registered parity checks")


if __name__ == "__main__":
    main()
