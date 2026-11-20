import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.prl_residual import CHANNELS, PrlResidual


class Identity(torch.nn.Module):
    def forward(self, inputs):  # DRUNet signature: image ⊕ σ map → image
        return inputs[:, :3]


def setup():
    torch.manual_seed(0)
    eye = torch.eye(3)[None].repeat(3, 1, 1)
    op = MotionBlur(eye, torch.full((3,), 1 / 3), (16, 16), cache_entries=0)
    return op, torch.rand(3, 16, 16) * 0.8 + 0.1, torch.ones(16, 16, dtype=torch.bool)


def test_zero_init_is_plain_prl_and_head_gets_gradient():
    op, y, mask = setup()
    model = PrlResidual(
        Identity(),
        dict(width=8, encoder=(1, 1), decoder=(1, 1), middle=1),
        scale=(22.0, -2.7, 0.68),
    )
    outs, iters, ratios = model(y, op, mask, 0.03)
    assert len(outs) == 8 and len(iters) == 8 and model.head.intro.in_channels == CHANNELS
    model.head.outro.bias.data.fill_(0.01)
    outs2, _, ratios2 = model(y, op, mask, 0.03)
    assert not torch.allclose(outs[-1], outs2[-1])
    assert max(r for r, _ in ratios) == 0 and min(r for r, _ in ratios2) > 0
    outs2[-1].sum().backward()
    assert model.head.outro.weight.grad is not None
    assert all(p.grad is None for p in model.prior.parameters())


class Tiny(torch.nn.Module):  # a trainable stand-in, identity at init
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 3, 1, bias=False)
        self.conv.weight.data.zero_()
        self.conv.weight.data[:, :3, 0, 0] = torch.eye(3)

    def forward(self, inputs):
        return self.conv(inputs)


def test_finetune_arm_is_plain_prl_at_init_and_prior_gets_gradient():
    op, y, mask = setup()
    plain, _, _ = PrlResidual(Identity(), None)(y, op, mask, 0.03)
    model = PrlResidual(Tiny(), None, train_prior=True)
    outs, _, ratios = model(y, op, mask, 0.03)
    assert ratios == [] and torch.allclose(outs[-1], plain[-1], atol=1e-6)
    outs[-1].sum().backward()
    assert model.prior.conv.weight.grad is not None
