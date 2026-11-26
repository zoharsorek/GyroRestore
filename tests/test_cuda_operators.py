"""Exact subpixel exposure and adjoint fixture shared by the Metal and CUDA backends."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from gyrorestore import exposure


def cuda_kernels():
    pytest.importorskip("cupy")
    path = Path(__file__).resolve().parents[1] / "tools/gyrovd_cuda.py"
    spec = importlib.util.spec_from_file_location("gyrovd_cuda", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CudaKernels()


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_half_pixel_exposure_and_transpose(device):
    if device == "mps":
        if not torch.backends.mps.is_available():
            pytest.skip("Metal unavailable")
        ops = exposure
    else:
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        ops = cuda_kernels()

    geometry = np.repeat(np.eye(3, dtype=np.float32)[None], 3, axis=0)
    geometry[:, 0, 2] = [-0.5, 0, 0.5]
    x = torch.arange(3 * 6 * 8, dtype=torch.float32).reshape(3, 6, 8) / 11
    image, valid, cache = ops.render(x.to(device), geometry)
    expected = torch.zeros_like(x)
    expected[:, :, 1:-1] = 0.125 * x[:, :, :-2] + 0.75 * x[:, :, 1:-1] + 0.125 * x[:, :, 2:]
    torch.testing.assert_close(image.cpu(), expected)
    mask = torch.zeros((6, 8), dtype=torch.bool)
    mask[:, 1:-1] = True
    assert torch.equal(valid.cpu().bool(), mask)
    mask[1::2, 2::2] = False
    out = ops.transpose(x.to(device), mask.to(device), cache).cpu()
    active = torch.cat([x, torch.ones_like(x[:1])]) * mask
    expected_adj = active * 0.75
    expected_adj[:, :, 1:] += active[:, :, :-1] * 0.125
    expected_adj[:, :, :-1] += active[:, :, 1:] * 0.125
    torch.testing.assert_close(out, expected_adj)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_packed_forest_channel_roots():
    ops = cuda_kernels()
    x = torch.tensor([[-0.5, 0.0, 0.5], [1.0, 0.0, -1.0], [1.0, 1.0, -1.0]], device="cuda")
    split, leaves, roots = [], [], []
    for c in range(3):
        root = len(split)
        split.extend([[c, root + 1, root + 2, 0], [-1, 0, 0, 0], [-1, 0, 0, 0]])
        leaves.extend([0.0, float(c + 1), -float(c + 1)])
        roots.extend([root] * 96)
    args = [
        torch.tensor(a, dtype=d, device="cuda")
        for a, d in [(split, torch.int32), (leaves, torch.float32), (roots, torch.int32)]
    ]
    result = torch.empty_like(x)
    ops.launch("forest", 9, x, *args, 3, result)
    expected = torch.where(x <= 0, 1.0, -1.0) * torch.arange(1, 4, device="cuda")[:, None] * 96
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
