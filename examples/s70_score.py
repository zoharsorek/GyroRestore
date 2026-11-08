"""Score completed real monitor scenes with local weights while MPS restoration runs."""

import json
import time
from importlib.metadata import version

import numpy as np
import torch
from PIL import Image
from s37_recipe_isolation import save_json
from s50_real_development import metrics
from s67_bundle import sha256
from s70_real import ROOT


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    plan = json.loads((ROOT / "plan.json").read_text())
    assert all(sha256(p) == h for p, h in plan["metric_weight_sha256"].items())
    save_json(
        ROOT / "metric-execution.json",
        dict(
            pyiqa=version("pyiqa"),
            torch=str(torch.__version__),
            device="CPU",
            scorer_source_sha256=sha256("examples/s50_real_development.py"),
            worker_source_sha256=sha256(__file__),
            metric_weights=plan["metric_weight_sha256"],
            scores="TopIQ-NR KonIQ and NIQE-MATLAB on identically encoded PNGs; no PSNR.",
        ),
    )
    scorers = metrics()
    pending = set(plan["scenes"])
    while pending:
        for scene in plan["scenes"]:
            if scene not in pending:
                continue
            folder = ROOT / scene
            if not (folder / "restoration.json").exists():
                continue
            target = folder / "scores.json"
            if target.exists():
                rows = json.loads(target.read_text())
                assert all(
                    sha256(folder / f"{arm}.png") == row["sha256"]
                    for arm, row in rows["arms"].items()
                )
            else:
                rows = {}
                for arm in plan["arms"]:
                    image = folder / f"{arm}.png"
                    pixels = np.array(Image.open(image).convert("RGB"), dtype=np.float32) / 255
                    t = torch.from_numpy(pixels).permute(2, 0, 1)[None]
                    rows[arm] = dict(
                        sha256=sha256(image), **{name: float(f(t)) for name, f in scorers.items()}
                    )
                save_json(target, dict(scene=scene, arms=rows))
            pending.remove(scene)
            print("SCORED", scene, "remaining", len(pending), flush=True)
        if pending:
            time.sleep(5)


if __name__ == "__main__":
    main()
