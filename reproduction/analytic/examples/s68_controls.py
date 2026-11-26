"""Fixed-H experiment settings and reference-based diagnostic measurements."""

import math

import torch
import torch.nn.functional as F

NOISE_SIGMA = 0.005
ARMS = {
    "one_terminal": dict(stages=1, start_sigma=NOISE_SIGMA),
    "four_continuation": dict(stages=4, start_sigma=49 / 255),
    "eight_continuation": dict(stages=8, start_sigma=49 / 255),
    "one_original_start": dict(stages=1, start_sigma=49 / 255),
}


def masks(sharp, support):
    """Fixed central192 scoring; flat reference regions are evaluation-only."""
    inside = torch.zeros_like(support)
    inside[96:288, 96:288] = True
    neighbours = F.avg_pool2d(support.float()[None, None], 3, 1, 1)[0, 0] == 1
    score = inside & neighbours
    dx = (sharp[:, 1:-1, 2:] - sharp[:, 1:-1, :-2]) / 2
    dy = (sharp[:, 2:, 1:-1] - sharp[:, :-2, 1:-1]) / 2
    gradient = torch.ones_like(support, dtype=sharp.dtype)
    gradient[1:-1, 1:-1] = (dx.square() + dy.square()).mean(0).sqrt()
    return dict(score=score, flat=score & (gradient <= 0.01))


def observation(clean, support, seed):
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed)) * NOISE_SIGMA
    return clean + noise * support


def measures(image, sharp, scopes):
    """Unclipped PSNR and artifact proxies; no claim that one proxy proves no ringing."""
    error = image.double() - sharp.double()
    laplacian = F.conv2d(
        error[None],
        error.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).expand(3, 1, 3, 3),
        padding=1,
        groups=3,
    )[0]
    result = {}
    for name, mask in scopes.items():
        if not mask.any():
            result[name] = dict(
                pixels=0,
                psnr_unclipped=None,
                rmse=None,
                laplacian_error_rms=None,
                outside01_fraction=None,
            )
            continue
        mse = float(error[:, mask].square().mean())
        result[name] = dict(
            pixels=int(mask.sum()),
            psnr_unclipped=-10 * math.log10(max(mse, 1e-30)),
            rmse=math.sqrt(mse),
            laplacian_error_rms=float(laplacian[:, mask].square().mean().sqrt()),
            outside01_fraction=float(((image[:, mask] < 0) | (image[:, mask] > 1)).double().mean()),
        )
    return result
