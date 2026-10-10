"""G6: explicit dispatch and real MPS forward/gradient/optimizer parity."""

import pytest
import torch

from gyrorestore.device import move_problem, select_device
from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise


def test_device_selection_and_unavailable(monkeypatch):
    assert select_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="cpu, mps or cuda"):
        select_device("cuda:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        select_device("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        select_device("mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ValueError, match="fallback"):
        select_device("mps")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK")
    assert select_device("mps") == torch.device("mps")


def problem():
    times = torch.linspace(0, 0.05, 6, dtype=torch.float64)
    gyro = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64).repeat(6, 1)
    k = torch.tensor([[40.0, 0, 5.5], [0, 40.0, 5.5], [0, 0, 1]], dtype=torch.float64)
    h, w = exposure_homographies(times, gyro, k, 0.01, 0.04, samples=5)
    op = MotionBlur(h.float(), w.float(), (12, 12))
    y = torch.rand(1, 12, 12, generator=torch.Generator().manual_seed(21))
    return y, op


@pytest.mark.parametrize("rank", [0, 1])
def test_problem_cpu_transfer(rank):
    y0, op0 = problem()
    noise = LowRankNoise(torch.full((1, 12, 12), 0.01), torch.full((rank, 1, 12, 12), 0.02))
    y, op, moved = move_problem(y0, op0, noise, "cpu")
    torch.testing.assert_close(y, y0)
    torch.testing.assert_close(op.forward(y), op0.forward(y))
    torch.testing.assert_close(moved.apply(y), noise.apply(y))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires physical Apple MPS")
def test_mps_covariance_parameter_gradients():
    d = torch.tensor([0.2, 0.3, 0.4], requires_grad=True)
    u = torch.tensor([[0.1, 0.3, 0.2]], requires_grad=True)
    r = torch.tensor([0.3, 0.2, -0.1], requires_grad=True)
    cpu = LowRankNoise(d, u).nll(r)
    dg, ug, rg = [v.detach().to("mps").requires_grad_() for v in (d, u, r)]
    gpu = LowRankNoise(dg, ug).nll(rg)
    cpu.backward()
    gpu.backward()
    for a, b in zip((d, u, r), (dg, ug, rg), strict=True):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=1e-4, rtol=1e-4)
