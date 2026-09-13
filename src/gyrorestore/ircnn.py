"""Original IRCNN classes and frozen, stage-specific pretrained denoisers."""

import ast
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from gyrorestore.device import select_device
from gyrorestore.intake import sha256

VENDOR = Path(__file__).parent / "_vendor/ircnn"
CHECKPOINT_SHA256 = "a5fb2ea80cf97d84cd539a6c576033c8daaaaee4a9dbf3e6aa9b6c4fcaf68dcf"


def original_definitions():
    """Execute original sequential helper and IRCNN class, avoiding unrelated imports."""
    origin = json.loads((VENDOR / "ORIGIN.json").read_text())
    namespace = {"nn": nn, "OrderedDict": OrderedDict}
    for file, name in [("basicblock.py", "sequential"), ("network_dncnn.py", "IRCNN")]:
        path = VENDOR / file
        if sha256(path) != origin["files"][file]:
            raise ValueError("IRCNN source checksum mismatch")
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if getattr(n, "name", None) == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        namespace["B"] = SimpleNamespace(sequential=namespace["sequential"])
    return namespace["IRCNN"]


def load_stages(checkpoint, noise_levels, *, device="cpu"):
    """Freeze separate models so loading a new stage never mutates an earlier graph."""
    levels = np.asarray(noise_levels)
    if levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all():
        raise ValueError("require finite nonempty noise schedule")
    indices = np.ceil(levels * 255 / 2).astype(int) - 1
    if (indices < 0).any() or (indices > 24).any():
        raise ValueError("IRCNN noise schedule exceeds the released bank")
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("IRCNN checkpoint checksum mismatch")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    constructor = original_definitions()
    models = nn.ModuleList()
    for index in indices:
        model = constructor(in_nc=1, out_nc=1, nc=64)
        model.load_state_dict(state[str(index)], strict=True)
        models.append(model.eval().requires_grad_(False).to(select_device(device)))
    return models
