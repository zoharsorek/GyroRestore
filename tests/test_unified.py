"""Independent interface, identity, frozen-gradient, and serial-chain checks."""

import pytest
import torch
from torch import nn

from gyrorestore import unified
from gyrorestore.refine import Refiner


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.9))

    def forward(self, x):
        return x[:, :3] * self.gain + x[:, 3:]


def post():
    return unified.DenoiseRefine(Denoiser(), Refiner(width=2, encoder=(1,), decoder=(1,), middle=1))


def test_post_identity_gamma_conversion_and_input_gradient():
    model = post().train()
    x = torch.full((1, 3, 9, 11), 0.25, requires_grad=True)
    output, blended, denoised = model(x, x.detach(), torch.tensor(0.01))
    assert torch.equal(output, x) and torch.equal(blended, x)
    noise = 0.01 * 0.25 ** (1 / 2.2 - 1) / 2.2
    reference = (0.9 * 0.25 ** (1 / 2.2) + noise) ** 2.2
    torch.testing.assert_close(denoised, torch.full_like(x, reference))
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert model.trust.grad != 0
    assert model.denoiser.gain.grad is None and not model.denoiser.training
    with torch.no_grad():
        model.trust.fill_(0.5)
    x.grad = None
    model(x, x.detach(), torch.tensor(0.01))[0].sum().backward()
    assert x.grad.abs().min() > 0
    model.eval()
    with torch.no_grad():
        a = model(x, x, torch.tensor(0.01))
    assert a[0].shape == x.shape


def test_grid_pixel_units_and_real_native_anchor(monkeypatch):
    h = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    h[:, 0, 2] = torch.tensor([1, 2, 3])
    d = unified.trajectory_grid(h, (20, 32), (2, 4))
    torch.testing.assert_close(d[..., 0], torch.arange(1, 4, dtype=h.dtype).expand(8, 3))
    assert torch.count_nonzero(d[..., 1]) == 0
    base = torch.randn(1, 16, 4, 4)
    monkeypatch.setattr(unified.kernel_set, "native_field", lambda *args: base[0] + args[-1][0])
    item = dict(y=torch.zeros(3, 8, 8), geometry=None, case=1, box=(0, 0))
    assert torch.equal(unified.native_field(item, torch.zeros(10)), base)
    item.update(case=None, native_zero=base, native_anchor=base + 0.01)
    assert torch.equal(unified.native_field(item, torch.zeros(10)), item["native_anchor"])
    pred = torch.ones(10, requires_grad=True)
    unified.native_field(item, pred).sum().backward()
    assert pred.grad[0] == base.numel()


class Recipe(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.ones(1, 10) * 0.01)

    def with_scale(self, *args):
        return self.value, self.value[:, :1]


class PMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.02))

    def forward(self, d, t, mass, image, field, grid):
        return torch.ones_like(field) * self.scale * d.mean()


class Restorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, image, field, other, step):
        assert field is other and step == 100
        return image + self.scale * field.mean()


def test_complete_chain_gradients_zero_field_and_reload(monkeypatch):
    def trajectory(g, pred, scale):
        h = torch.eye(3).repeat(3, 1, 1)
        h[:, 0, 2] = pred[0] + 1
        return h, torch.arange(3).float(), torch.ones(3) / 3

    monkeypatch.setattr(unified.kernel_set, "trajectory", trajectory)
    monkeypatch.setattr(
        unified.kernel_set, "native_field", lambda *args: torch.ones(16, 4, 4) * args[-1][0]
    )
    model = unified.UnifiedNativeChain(Recipe(), PMA(), Restorer(), post())
    item = dict(
        y=torch.ones(3, 8, 8) * 0.3,
        inputs_h=torch.zeros(9, 2, 2),
        gyro=torch.zeros(3, 64),
        sigma_n=torch.tensor(0.01),
        geometry=None,
        case=1,
        box=(0, 0),
    )
    output = model(item)
    output["final"].sum().backward()
    for parameter in (model.recipe.value, model.pma.scale, model.restorer.scale):
        assert parameter.grad.abs().sum() > 0
    assert model.post.refiner.outro.weight.grad.abs().sum() > 0
    assert torch.count_nonzero(output["recipe"][[4, 5, 6]]) == 0
    zero = model(item, use_gyro=False)
    assert torch.count_nonzero(zero["field"]) == 0
    assert torch.equal(zero["final"], item["y"][None])
    fresh = unified.UnifiedNativeChain(Recipe(), PMA(), Restorer(), post())
    fresh.load_state_dict(model.state_dict())
    torch.testing.assert_close(fresh(item)["final"], output["final"], rtol=0, atol=0)


def test_complete_loader_checks_hash_and_architecture_without_initial_weights(
    tmp_path, monkeypatch
):
    from gyrorestore import drunet, gyrodeblur, native_adapter, refine
    from gyrorestore.intake import sha256

    original = unified.UnifiedNativeChain(Recipe(), PMA(), Restorer(), post())
    monkeypatch.setattr(unified.kernel_set, "UncertainRecipeHead", Recipe)
    monkeypatch.setattr(native_adapter, "NativePMA", lambda **kwargs: PMA())
    monkeypatch.setattr(gyrodeblur, "network", Restorer)
    monkeypatch.setattr(drunet, "DRUNet", lambda **kwargs: Denoiser())
    monkeypatch.setattr(
        refine, "Refiner", lambda **kwargs: Refiner(width=2, encoder=(1,), decoder=(1,), middle=1)
    )
    payload = dict(
        protocol={"architecture": unified.ARCHITECTURE}, state_dict=original.state_dict()
    )
    path = tmp_path / "complete.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checksum"):
        unified.load_unified(path, expected_sha256="invalid")
    loaded = unified.load_unified(path, expected_sha256=sha256(path))
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    for name, value in loaded.state_dict().items():
        assert torch.equal(value, original.state_dict()[name])
    payload["protocol"]["architecture"] = "unknown"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="architecture"):
        unified.load_unified(path, expected_sha256=sha256(path))
