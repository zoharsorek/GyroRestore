"""019 §77t Hybrid: init identities (G/E = released GyroDeblurNet, C = x_phys) and gradients."""

from pathlib import Path

import pytest
import torch

from gyrorestore import gyrodeblur
from gyrorestore.hybrid import Hybrid

GDN = Path.home() / "thesis/weights/gdn_synth_epoch300.pt"


def inputs(seed=0, n=32):
    g = torch.Generator().manual_seed(seed)
    y, xp, hx = (torch.rand(1, 3, n, n, generator=g) for _ in range(3))
    field = torch.randn(1, 16, n // 2, n // 2, generator=g)
    mask = (torch.rand(1, 1, n, n, generator=g) > 0.2).float()
    return y, field, xp, hx, mask


@pytest.mark.skipif(not GDN.exists(), reason="released GyroDeblurNet weights not present")
def test_init_identities():
    y, field, xp, hx, mask = inputs()
    ref = gyrodeblur.load_network(GDN, device="cpu")(y, field, field, 100)
    with torch.no_grad():
        for arm in ("G", "E"):
            out = Hybrid(arm, str(GDN))(y, field, xp, hx, mask)
            assert torch.allclose(out, ref, atol=1e-5), arm
        assert torch.equal(Hybrid("C", str(GDN))(y, field, xp, hx, mask), xp)


def test_physics_inputs_get_gradient():
    y, field, xp, hx, mask = inputs(1)
    for arm in ("E", "C"):
        m = Hybrid(arm)
        m(y, field, xp, hx, mask).square().mean().backward()
        assert m.net.intro.weight.grad[:, 3:].abs().sum() > 0 or arm == "C", arm
        assert m.net.ending.weight.grad.abs().sum() > 0, arm
