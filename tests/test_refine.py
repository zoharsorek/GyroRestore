"""019 §13: the refinement head starts as the identity and loads backbone-only checkpoints."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from gyrorestore.refine import RefineHead


def test_head_is_identity_at_init_and_trains():
    head = RefineHead(width=8, blocks=1)
    x, y = torch.rand(3, 16, 16), torch.rand(3, 16, 16)
    mask = torch.ones(1, 16, 16, dtype=torch.bool)
    out = head(x, y, x - y, mask)
    assert torch.equal(out, x)
    out.square().mean().backward()
    assert head.net[-1].weight.grad.abs().sum() > 0  # the zero layer receives gradient


def test_unrolled_with_head_equals_backbone_at_init():
    from test_unrolled import shift_operator, tiny_prior

    from gyrorestore.unrolled import Unrolled

    y = torch.rand(3, 16, 16, dtype=torch.float64)
    op = shift_operator((16, 16))
    mask = op.mask.expand(3, -1, -1)
    base = Unrolled(tiny_prior(), iterations=2, cg_steps=2).double()
    head = Unrolled(tiny_prior(), iterations=2, cg_steps=2, head=RefineHead(8, 1)).double()
    torch.testing.assert_close(
        head(y, 0.02, op, mask)[0], base(y, 0.02, op, mask)[0], rtol=0, atol=0
    )
