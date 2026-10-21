"""Our GyroBlur-Synth scoring equals GyroDeblurNet's official test.py, verbatim.

Source: github.com/hmyang0727/GyroDeblurNet (test.py, real_data/test.py).

Official: result = (result.clamp(0, 1) * 255).type(torch.ByteTensor)...; PSNR(sharp, result);
SSIM(sharp, result, channel_axis=2) with skimage defaults. Real data: saved as
((clamp(0, 1)) ** (1/2.2)) * 255 -> ByteTensor (no NR metric code in the repo).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as PSNR
from skimage.metrics import structural_similarity as SSIM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402


def test_s_metrics_equal_official_verbatim():
    rng = np.random.default_rng(0)
    for _ in range(3):
        sharp = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
        pred = torch.from_numpy(rng.random((3, 64, 96)) * 1.2 - 0.1).float()
        result = (pred[None].clamp(0, 1) * 255).type(torch.ByteTensor)[0].numpy().transpose(1, 2, 0)
        ours = gyroblur_metrics(pred, sharp)
        assert ours["psnr_db"] == PSNR(sharp, result)
        assert ours["ssim"] == SSIM(sharp, result, channel_axis=2)


def test_real_save_encoding_equals_official_verbatim():
    from r_gyroblur_real import encode

    x = torch.rand(3, 32, 48) * 1.2 - 0.1
    official = (((x[None].clamp(0, 1)) ** (1 / 2.2)) * 255).type(torch.ByteTensor)[0].numpy()
    assert np.array_equal(encode(x), official.transpose(1, 2, 0))
