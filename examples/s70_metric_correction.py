"""Correct S70 NIQE parameters without changing inference or original scores."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyiqa
import torch
from PIL import Image
from s37_recipe_isolation import save_json
from s67_bundle import sha256
from s70_real import ROOT


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model = Path.home() / ".cache/torch/hub/pyiqa/niqe_matlab_params.mat"
    assert model.is_file()
    plan = json.loads((ROOT / "plan.json").read_text())
    metric = pyiqa.create_metric("niqe_matlab", device="cpu", pretrained_model_path=str(model))
    save_json(
        ROOT / "metric-correction.json",
        dict(
            reason="Original S50 adapter overrides NIQE-MATLAB with standard NIQE parameters. "
            "Original scores.json and metric-execution.json retained unchanged. "
            "Only NIQE is recomputed using the installed variant's default cached parameters.",
            model=str(model),
            model_sha256=sha256(model),
            pyiqa=version("pyiqa"),
            torch=str(torch.__version__),
            source_sha256=sha256(__file__),
            architecture_sha256=sha256(pyiqa.archs.niqe_arch.__file__),
        ),
    )
    for scene in plan["scenes"]:
        folder = ROOT / scene
        original = json.loads((folder / "scores.json").read_text())
        rows = json.loads(json.dumps(original))
        for arm, row in rows["arms"].items():
            path = folder / f"{arm}.png"
            assert sha256(path) == row["sha256"]
            pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
            tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None]
            row["niqe"] = float(metric(tensor))
        save_json(folder / "scores-corrected.json", rows)
        print("CORRECTED", scene, flush=True)


if __name__ == "__main__":
    main()
