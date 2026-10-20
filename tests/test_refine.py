"""019 §13: the refinement head starts as the identity, trains, and reaches far."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_unrolled import shift_operator, tiny_prior  # noqa: E402

from gyrorestore.refine import RefineHead  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402


def test_head_is_identity_at_init_and_trains():
    head = RefineHead(width=8, encoder=(1, 1, 1), decoder=(1, 1, 1), middle=1).double()
    op = shift_operator((32, 32))
    x, y = torch.rand(3, 32, 32, dtype=torch.float64), torch.rand(3, 32, 32, dtype=torch.float64)
    out = head(x, y, op, op.mask)
    assert torch.equal(out, x)
    out.square().mean().backward()
    assert head.outro.weight.grad.abs().sum() > 0  # the zero layer receives gradient


def test_unrolled_with_head_equals_backbone_at_init():
    y = torch.rand(3, 32, 32, dtype=torch.float64)
    op = shift_operator((32, 32))
    mask = op.mask.expand(3, -1, -1)
    base = Unrolled(tiny_prior(), iterations=2, cg_steps=2).double()
    head = RefineHead(width=8, encoder=(1, 1, 1), decoder=(1, 1, 1), middle=1)
    model = Unrolled(tiny_prior(), iterations=2, cg_steps=2, head=head).double()
    torch.testing.assert_close(
        model(y, 0.02, op, mask)[0], base(y, 0.02, op, mask)[0], rtol=0, atol=0
    )


def test_receptive_field_is_global():
    """A one-pixel change of y moves the (non-zero) head's output everywhere, via the FFT block."""
    torch.manual_seed(0)
    head = RefineHead(width=8, encoder=(1, 1, 1), decoder=(1, 1, 1), middle=1).double()
    torch.nn.init.normal_(head.outro.weight, std=0.1)
    op = shift_operator((64, 64))
    x, y = torch.rand(3, 64, 64, dtype=torch.float64), torch.rand(3, 64, 64, dtype=torch.float64)
    a = head(x, y, op, op.mask)
    y2 = y.clone()
    y2[:, 2, 2] += 1.0
    b = head(x, y2, op, op.mask)
    assert (a - b)[:, 60:, 60:].abs().max() > 0  # 58 px away still reacts


def test_head_handles_sizes_not_divisible_by_the_unet():
    """V1 frames are not multiples of 8 at every level: pad, then crop back (019 §13 V1 crash)."""
    head = RefineHead(width=8, encoder=(1, 1, 1), decoder=(1, 1, 1), middle=1).double()
    torch.nn.init.normal_(head.outro.weight, std=0.1)
    op = shift_operator((36, 44))
    x, y = torch.rand(3, 36, 44, dtype=torch.float64), torch.rand(3, 36, 44, dtype=torch.float64)
    assert head(x, y, op, op.mask).shape == x.shape
