"""Denoiser-swap local tests T1-T3, T5, T6 (docs/denoiser-swap-spec.md); T4 is the MPS run."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

from gyrorestore._vendor.restormer import restormer_arch as arch  # noqa: E402

WEIGHTS = ROOT.parent / "weights"
SHARP = ROOT / "data/GyroBlur-Synth/train/sharp/000001.png"
need_weights = pytest.mark.skipif(
    not (WEIGHTS / "restormer_gaussian_color_denoising_blind.pth").exists(), reason="no weights"
)


def test_to_3d_and_to_4d_match_the_rearrange_patterns():
    x = torch.randn(2, 5, 3, 4)
    y = arch.to_3d(x)
    for b, c, h, w in np.ndindex(*x.shape):
        assert y[b, h * 4 + w, c] == x[b, c, h, w]  # 'b c h w -> b (h w) c'
    assert torch.equal(arch.to_4d(y, 3, 4), x)


def test_attention_matches_an_explicit_per_head_reference():
    torch.manual_seed(0)
    attention = arch.Attention(dim=8, num_heads=2, bias=False).eval()
    x = torch.randn(1, 8, 5, 6)
    qkv = attention.qkv_dwconv(attention.qkv(x))
    q, k, v = qkv.chunk(3, dim=1)
    heads = []
    for head in range(2):  # 'b (head c) h w -> b head c (h w)': head-major channel blocks
        part = slice(head * 4, head * 4 + 4)
        qh, kh, vh = (t[0, part].reshape(4, -1) for t in (q, k, v))
        qh, kh = (torch.nn.functional.normalize(t, dim=-1) for t in (qh, kh))
        weights = ((qh @ kh.T) * attention.temperature[head]).softmax(-1)
        heads.append((weights @ vh).reshape(4, 5, 6))
    expected = attention.project_out(torch.cat(heads)[None])
    with torch.no_grad():
        assert torch.allclose(attention(x), expected, atol=1e-6)


def _psnr(a, b):
    return 10 * math.log10(1 / float((a - b).square().mean()))


def _crop():
    image = np.asarray(Image.open(SHARP).convert("RGB"), np.float32)[200:328, 400:528] / 255
    return torch.from_numpy(image).permute(2, 0, 1)[None]


@need_weights
@pytest.mark.skipif(not SHARP.exists(), reason="no S data")
@pytest.mark.parametrize(
    "name,sigma", [("blind", 25), ("sigma15", 15), ("sigma25", 25), ("sigma50", 50)]
)
def test_released_models_load_strictly_and_denoise(name, sigma):
    from denoiser_swap import load_restormer

    model = load_restormer(WEIGHTS / f"restormer_gaussian_color_denoising_{name}.pth", "cpu")
    clean = _crop()
    noisy = (
        clean + torch.randn(clean.shape, generator=torch.Generator().manual_seed(0)) * sigma / 255
    )
    with torch.no_grad():
        out = model(noisy)
    assert _psnr(out, clean) > _psnr(noisy, clean) + 5


def test_snap_picks_the_nearest_released_sigma_in_log_scale():
    from denoiser_swap import snap

    expected = {49: 50, 36: 50, 30: 25, 20: 25, 19: 15, 12: 15, 7.65: 15}
    assert {s: snap(s / 255) for s in expected} == expected


@need_weights
@pytest.mark.skipif(not SHARP.exists(), reason="no S data")
def test_sigma15_model_at_floor3_noise_is_not_oversmoothing():
    """T6 (revised): the sigma15 model on 7.65/255 noise improves the input by > 5 dB and is
    within 0.5 dB of the blind model, so snapping the late stages to sigma15 is sound."""
    from denoiser_swap import load_restormer

    plain = load_restormer(WEIGHTS / "restormer_gaussian_color_denoising_sigma15.pth", "cpu")
    blind = load_restormer(WEIGHTS / "restormer_gaussian_color_denoising_blind.pth", "cpu")
    clean = _crop()
    noisy = (
        clean + torch.randn(clean.shape, generator=torch.Generator().manual_seed(1)) * 7.65 / 255
    )
    with torch.no_grad():
        p15, pb = _psnr(plain(noisy), clean), _psnr(blind(noisy), clean)
    assert p15 > _psnr(noisy, clean) + 5 and p15 > pb - 0.5
