"""G6: explicit dispatch and real MPS forward/gradient/optimizer parity."""

import pytest
import torch

from gyrorestore.device import move_problem, select_device
from gyrorestore.metrics import image_metrics
from gyrorestore.model import UnrolledRestorer
from gyrorestore.synthetic import make_example
from gyrorestore.uncertainty import LowRankNoise


def test_device_selection_and_unavailable(monkeypatch):
    assert select_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="cpu or mps"):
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


@pytest.mark.parametrize("mode", ["none", "diagonal", "structured"])
def test_problem_cpu_transfer(mode):
    sample = make_example(21, size=12)
    noise = sample.noise(sample.observed, mode)
    y, op, moved = move_problem(sample.observed, sample.operator, noise, "cpu")
    torch.testing.assert_close(y, sample.observed)
    torch.testing.assert_close(op.forward(y), sample.operator.forward(y))
    torch.testing.assert_close(moved.apply(y), noise.apply(y))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires physical Apple MPS")
@pytest.mark.parametrize("mode", ["none", "diagonal", "structured"])
def test_mps_output_gradient_optimizer_and_psnr(mode):
    torch.manual_seed(14)
    sample = make_example(83, size=12)
    noise = sample.noise(sample.observed, mode)
    cpu = UnrolledRestorer(width=4, stages=2, cg_steps=3, initial_beta=10000)
    gpu = UnrolledRestorer(width=4, stages=2, cg_steps=3, initial_beta=10000).to("mps")
    gpu.load_state_dict(cpu.state_dict())
    y, op, moved = move_problem(sample.observed, sample.operator, noise, "mps")
    x_cpu = cpu(sample.observed, sample.operator, noise)
    x_gpu = gpu(y, op, moved)
    torch.testing.assert_close(x_gpu.cpu(), x_cpu, atol=1e-4, rtol=1e-4)
    (x_cpu - sample.sharp).square().mean().backward()
    (x_gpu - sample.sharp.to("mps")).square().mean().backward()
    for a, b in zip(cpu.parameters(), gpu.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad.cpu(), atol=1e-4, rtol=1e-4)
    torch.optim.Adam(gpu.parameters()).step()
    assert all(p.isfinite().all() for p in gpu.parameters())
    mask = sample.operator.mask[None]
    a = image_metrics(x_cpu.detach(), sample.sharp, mask)
    b = image_metrics(x_gpu.detach(), sample.sharp.to("mps"), mask.to("mps"))
    assert abs(a["psnr_db"] - b["psnr_db"]) <= 0.01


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
