import pytest
import torch

from gyrorestore.adapter import AdaptedDRUNet, LoRAConv2d, param_report
from gyrorestore.drunet import DRUNet, gamma_denoise

WIDTHS = (8, 16, 32, 64)


def pair(device="cpu"):
    torch.manual_seed(0)
    plain = DRUNet(3, WIDTHS, 2).eval().to(device)
    return plain, AdaptedDRUNet(plain, rank=2, stem_width=12).to(device)


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_untrained_adapter_is_bit_exact(device):
    plain, adapted = pair(device)
    x = torch.rand(1, 4, 24, 32, device=device)
    cond = torch.randn(1, 4, 24, 32, device=device)
    with torch.no_grad():
        assert torch.equal(adapted(x, cond), plain(x))
        image = torch.rand(3, 21, 30, device=device)  # odd size: gamma_denoise pads to ×8
        adapted.cond = torch.randn(1, 4, 21, 30, device=device)
        a = gamma_denoise(adapted, image, 0.1, sigma_map=True)
        assert torch.equal(a, gamma_denoise(plain, image, 0.1, sigma_map=True))


def test_only_adapter_trains():
    plain, adapted = pair()
    frozen = {
        k: v.clone()
        for k, v in adapted.net.state_dict().items()
        if ".a." not in k and ".b." not in k
    }
    trainable = [p for p in adapted.parameters() if p.requires_grad]
    assert trainable
    assert sum(p.numel() for p in trainable) == param_report(adapted)["total"]
    x, cond = torch.rand(2, 4, 16, 16), torch.randn(2, 4, 16, 16)
    opt = torch.optim.SGD(trainable, lr=0.1)
    for _ in range(2):  # step 1 moves the zero-init B / inject; step 2 lets them carry signal
        opt.zero_grad()
        adapted(x, cond).square().mean().backward()
        opt.step()
    after = adapted.net.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in frozen.items())
    with torch.no_grad():
        assert not torch.equal(adapted(x, cond), plain(x))
    assert not any(isinstance(m, LoRAConv2d) for m in plain.modules())  # caller's DRUNet untouched
    assert set(adapted.trainable_state()) == {
        k for k, p in adapted.named_parameters() if p.requires_grad
    }
