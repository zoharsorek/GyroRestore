import torch

from gyrorestore.operator import MotionBlur
from gyrorestore.prl_residual import CHANNELS, PrlResidual


class Identity(torch.nn.Module):
    def forward(self, inputs):  # DRUNet signature: image ⊕ σ map → image
        return inputs[:, :3]


def test_zero_init_is_plain_prl_and_head_gets_gradient():
    torch.manual_seed(0)
    eye = torch.eye(
        3,
    )[None].repeat(3, 1, 1)
    op = MotionBlur(eye, torch.full((3,), 1 / 3), (16, 16), cache_entries=0)
    y = torch.rand(3, 16, 16) * 0.8 + 0.1
    mask = torch.ones(16, 16, dtype=torch.bool)
    model = PrlResidual(Identity(), width=8, encoder=(1, 1), decoder=(1, 1), middle=1)
    outs, iters, ratios = model(y, op, mask, 0.03)
    assert len(outs) == 8 and len(iters) == 8 and model.head.intro.in_channels == CHANNELS
    model.head.outro.bias.data.fill_(0.01)
    outs2, _, ratios2 = model(y, op, mask, 0.03)
    assert not torch.allclose(outs[-1], outs2[-1])
    assert max(ratios) == 0 and min(ratios2) > 0
    outs2[-1].sum().backward()
    assert model.head.outro.weight.grad is not None
    assert all(p.grad is None for p in model.prior.parameters())
