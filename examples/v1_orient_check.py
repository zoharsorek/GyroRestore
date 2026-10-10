#!/usr/bin/env python3
"""V1 like-for-like stage 1b (auditor guard; engineering only, no PSNR read)."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "examples")
import gate_g

from gyrorestore.benchmark import read_gyrodvd_frame

root = Path("/content/v1set")
spec = json.loads((root / "v1-like-for-like-set.json").read_text())
video, indices = next(iter(spec["frames"].items()))
folder = root / "GyroVD_Syn_train" / video
data = read_gyrodvd_frame(folder, indices[0])
b0 = gate_g.srgb_bytes(torch.from_numpy(data["blur"]).permute(2, 0, 1)).astype(np.float64)
gt = np.rot90(gate_g.stored_reference(folder, indices[0]), -1).astype(np.float64)
same = b0.shape == gt.shape
corr = float(np.corrcoef(b0.ravel(), gt.ravel())[0, 1]) if same else None
print("ORIENT", {"shape_b0": b0.shape, "shape_gt": gt.shape, "corr": corr})
sys.exit(0 if same and corr > 0.8 else 1)
