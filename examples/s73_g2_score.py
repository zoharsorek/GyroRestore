#!/usr/bin/env python3
"""019 §73 G2, descriptive: TopIQ-NR (KonIQ) and corrected NIQE-MATLAB on B2's real outputs,
with the §70 settings (s50 TopIQ; NIQE-MATLAB with its own cached params, as
s70_metric_correction). First re-scores scene 002's cached GyroDeblurNet PNG and asserts it
reproduces §70's corrected scores.
NR metrics have rewarded ghosting before (§23): descriptive only, never a claim.

    python examples/s73_g2_score.py --out DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyiqa
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s50_real_development import metrics  # noqa: E402

S70 = Path("../artifacts/real-development-stages-v1")


def tensor(path):
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)[None]


@torch.no_grad()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    args = a.parse_args()
    torch.set_num_threads(4)
    topiq = metrics()["topiq"]
    niqe = pyiqa.create_metric("niqe_matlab", device="cpu", pretrained_model_path=str(
        Path.home() / ".cache/torch/hub/pyiqa/niqe_matlab_params.mat"))  # fmt: skip
    ref = json.loads((S70 / "002" / "scores-corrected.json").read_text())["arms"]["gdn_cached"]
    t = tensor(S70 / "002" / "gdn_cached.png")
    check = dict(topiq=float(topiq(t)), niqe=float(niqe(t)))
    assert all(abs(check[k] - ref[k]) < 1e-5 for k in ("topiq", "niqe")), check
    print("REPRODUCES §70 002 gdn_cached", check, flush=True)
    rows = {}
    for folder in sorted(Path(args.out).iterdir()):
        if not (folder / "b2.json").exists():
            continue
        scene = folder.name
        t = tensor(folder / "b2.png")
        s70 = json.loads((S70 / scene / "scores-corrected.json").read_text())["arms"]
        rows[scene] = dict(b2=dict(topiq=float(topiq(t)), niqe=float(niqe(t))),
                           **{k: dict(topiq=s70[k]["topiq"], niqe=s70[k]["niqe"])
                              for k in ("input", "eight_tight", "gdn_cached")})  # fmt: skip
        r = rows[scene]
        print(
            f"SCORE {scene} TopIQ b2 {r['b2']['topiq']:.3f} cur8 {r['eight_tight']['topiq']:.3f} "
            f"gdn {r['gdn_cached']['topiq']:.3f} | NIQE b2 {r['b2']['niqe']:.2f} "
            f"cur8 {r['eight_tight']['niqe']:.2f} gdn {r['gdn_cached']['niqe']:.2f}",
            flush=True,
        )
    (Path(args.out) / "nr_scores.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
