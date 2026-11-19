import torch

from gyrorestore.cleaner import CHANNELS, Cleaner


def test_identity_at_init_and_gradient():
    m = Cleaner(width=8, encoder=(1, 1), decoder=(1, 1), middle=1)
    y = torch.rand(2, 3, 40, 56)
    feats = torch.rand(2, CHANNELS, 40, 56)
    out = m(y, feats)
    assert torch.equal(out, y)  # zero-init last conv: ŷ = y
    (out - 1).abs().mean().backward()
    assert m.net.outro.weight.grad.abs().sum() > 0
