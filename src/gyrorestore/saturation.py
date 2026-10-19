"""019 §13: input-derived saturation mask (never the dataset's sat_mask).

base = y >= threshold in any channel; `spread` adds H(H^T base) > 0.1, the observed streaks that a
blurred saturated source leaves below the clip level; `dilation` grows the mask by a 7x7 square.
Computed on the FULL frame (crop after, so neither step is truncated at crop borders).
"""

import numpy as np
import torch
from scipy.ndimage import binary_dilation

SPREAD_LEVEL = 0.1


def light(y, op, threshold: float, dilation: bool, spread: bool) -> np.ndarray:
    """y: H x W x 3 observed frame in [0, 1]; op: the frame's MotionBlur; returns H x W bool."""
    mask = (torch.as_tensor(y) >= threshold).any(-1)
    if spread:
        base = mask.to(op.weights.device, op.weights.dtype)[None].expand(3, -1, -1)
        mask = mask | (op.forward(op.adjoint(base))[0].cpu() > SPREAD_LEVEL)
    mask = mask.numpy()
    return binary_dilation(mask, structure=np.ones((7, 7), bool)) if dilation else mask
