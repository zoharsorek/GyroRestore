#!/usr/bin/env python3
"""Summarize §51 fixed candidates without further inference or model selection."""

import json
import random
import statistics
from pathlib import Path

import numpy as np
from PIL import Image
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json, sidecar


def main():
    out = ROOT / "benchmarks/s51-astra-direct-edits"
    spec = json.loads((out / "preregistration.json").read_text())
    rows = json.loads((out / "native_real_rows.json").read_text())
    assert len(rows) == 30
    real, keys = {}, {}
    (out / "strips").mkdir(exist_ok=True)
    for arm in spec["native_candidates"]:
        rr = [r for r in rows if r["arm"] == arm]
        assert sorted(r["scene"] for r in rr) == sorted(spec["real_calibration"])
        real[arm] = {k: statistics.mean(r[k] for r in rr) for k in ("niqe", "topiq")}
        diffs = []
        for scene in spec["real_calibration"]:
            base = np.asarray(Image.open(out / f"{scene}_baseline.png"))
            pix = np.asarray(Image.open(out / f"{scene}_{arm}.png"))
            diffs.append(float(np.abs(pix.astype(float) - base).mean()))
            if arm != "baseline":
                order = ["baseline", arm]
                random.Random(f"s51-{scene}-{arm}").shuffle(order)
                images = {"baseline": base, arm: pix}
                path = out / "strips" / f"{scene}-{arm}.png"
                Image.fromarray(np.concatenate([images[a] for a in order], axis=1)).save(path)
                sidecar(path)
                keys[path.name] = order
        real[arm]["mean_image_difference_255"] = statistics.mean(diffs)
    result = {
        "date": "2026-11-05",
        "native": json.loads((out / "native_summary.json").read_text()),
        "chain": json.loads((out / "chain_summary.json").read_text()),
        "real_calibration10": real,
        "gradient_steps": 0,
        "restorer_forwards": 86,
        "budget_note": (
            "54 GDN plus 16 initial and 16 verification CG/DRUNet forwards; "
            "refiner reuses CG/denoised results."
        ),
        "decision": (
            "No promotion. Tiny native recipe gain passes the sign screen but is not a material "
            "improvement; other edits fail. No real superiority established."
        ),
        "limits": spec["limits"],
        "artifacts": str(out),
        "sha256": {
            p.name: digest(p) for p in out.glob("*_rows.json") if not p.name.startswith(".")
        },
    }
    save_json(out / "blind_keys.json", keys)
    save_json(out / "summary.json", result)
    save_json(Path("reports/s51-astra-direct-edits.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
