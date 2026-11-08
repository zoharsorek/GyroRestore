#!/usr/bin/env python3
"""Paired development gate and descriptive real comparisons for the unified chain."""

import json
import random
import statistics
from pathlib import Path

import numpy as np
from PIL import Image
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json, sidecar


def paired(rows, arm, stage, reference, reference_stage, split):
    base = {
        r["case"]: r["psnr"]
        for r in rows
        if r["arm"] == reference and r["stage"] == reference_stage and r["split"] == split
    }
    values = [r for r in rows if r["arm"] == arm and r["stage"] == stage and r["split"] == split]
    assert {r["case"] for r in values} == set(base)
    changes = [r["psnr"] - base[r["case"]] for r in values]
    return dict(
        mean_delta=statistics.mean(changes),
        median_delta=statistics.median(changes),
        improved=sum(d > 0 for d in changes),
        n=len(changes),
        mean_psnr=statistics.mean(r["psnr"] for r in values),
    )


def main():
    out = ROOT / "benchmarks/s52-unified-native"
    status = json.loads((out / "status.json").read_text())
    assert status["complete"] and not status["smoke"]
    rows = json.loads((out / "synthetic_rows.json").read_text())
    real = json.loads((out / "real_rows.json").read_text())
    spec = json.loads((out / "protocol.json").read_text())
    result = dict(status=status, artifacts=str(out), synthetic={}, real_calibration10={})
    for split in ("development", "fit"):
        for arm in spec["arms"]:
            for stage in ("restored", "blended", "final"):
                result["synthetic"][f"{split}/{arm}/{stage}_vs_published"] = paired(
                    rows, arm, stage, "published", "final", split
                )
        result["synthetic"][f"{split}/full_vs_matched_zero"] = paired(
            rows, "unified_gyro", "final", "matched_zero_field", "final", split
        )
        result["synthetic"][f"{split}/refiner_contribution"] = paired(
            rows, "unified_gyro", "final", "unified_gyro", "blended", split
        )
        result["synthetic"][f"{split}/denoiser_contribution"] = paired(
            rows, "unified_gyro", "blended", "unified_gyro", "restored", split
        )
    gates = [
        result["synthetic"][key]
        for key in (
            "development/unified_gyro/final_vs_published",
            "development/full_vs_matched_zero",
        )
    ]
    result["development_gate"] = all(
        g["mean_delta"] > 0 and g["median_delta"] > 0 and g["improved"] >= 5 and g["n"] == 8
        for g in gates
    )
    (out / "strips").mkdir(exist_ok=True)
    keys = {}
    for arm in ("published", *spec["arms"]):
        group = [r for r in real if r["arm"] == arm]
        assert sorted(r["scene"] for r in group) == sorted(spec["real_calibration"])
        stats = {k: statistics.mean(r[k] for r in group) for k in ("niqe", "topiq")}
        diffs = []
        for scene in spec["real_calibration"]:
            base = np.asarray(Image.open(out / f"{scene}_published_final.png"))
            image = np.asarray(Image.open(out / f"{scene}_{arm}_final.png"))
            diffs.append(float(np.abs(image.astype(float) - base).mean()))
            if arm != "published":
                order = ["published", arm]
                random.Random(f"s52-{scene}-{arm}").shuffle(order)
                images = {"published": base, arm: image}
                path = out / "strips" / f"{scene}_{arm}.png"
                Image.fromarray(np.concatenate([images[a] for a in order], axis=1)).save(path)
                sidecar(path)
                keys[path.name] = order
        result["real_calibration10"][arm] = stats | {"mean_difference_255": statistics.mean(diffs)}
    result["integrity"] = {
        arm: json.loads((out / f"{arm}_integrity.json").read_text()) for arm in spec["arms"]
    }
    result["image_gradient_gate"] = json.loads((out / "image_gradient_gate.json").read_text())
    check = out / "standalone_inference_check.json"
    if check.exists():
        result["standalone_inference_check"] = json.loads(check.read_text())
    result["sha256"] = {
        name: digest(out / name)
        for name in (
            "unified_gyro_last.pt",
            "matched_zero_field_last.pt",
            "synthetic_rows.json",
            "real_rows.json",
        )
    }
    result["limits"] = spec["limitations"]
    save_json(out / "blind_keys.json", keys)
    save_json(out / "summary.json", result)
    save_json(Path("reports/s52-unified-native.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
