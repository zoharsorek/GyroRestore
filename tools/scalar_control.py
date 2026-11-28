"""Single-gain control using the same linear-RGB backprojection as the frozen hybrid."""

import json
import math
from pathlib import Path

import torch

from gyrorestore.initializer import predict


@torch.inference_mode()
def components(model, y, observed, field, geometry):
    initial = predict(model.net, y, field).clamp(0, 1)
    band_output, direction = model.update(y, initial, observed, geometry, model.gate)
    pre_tree = model._apply_readout(y, initial, band_output, direction)
    return initial, direction, pre_tree


def scalar_image(initial, direction, alpha):
    return (initial + alpha * direction).clamp(0, 1)


def load_gain(path):
    fit = json.loads(Path(path).read_text())
    alpha = float(fit["alpha"])
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Expected a finite nonnegative gain")
    if fit["train_frames"] != 320 or fit["train_crops"] != 640:
        raise ValueError("Expected the frozen gain from the complete source training panel")
    return alpha
