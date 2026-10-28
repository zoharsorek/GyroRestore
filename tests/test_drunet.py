import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from gyrorestore import drunet
from gyrorestore.intake import sha256


def tiny(channels=1):
    return drunet.DRUNet(channels, widths=(2, 4, 8, 16), blocks=2)


def test_unmodified_upstream_reference_and_state_keys():
    reference = json.loads((Path(__file__).parent / "fixtures/dpir-reference.json").read_text())
    model = tiny().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.sin(torch.arange(parameter.numel()).reshape(parameter.shape) * 0.1) * 0.03
            )
        output = model(torch.linspace(0, 1, 128).reshape(1, 2, 8, 8))
    assert set(model.state_dict()) == set(reference["state_keys"])
    torch.testing.assert_close(
        output.flatten(), torch.tensor(reference["output"]), atol=1e-8, rtol=1e-6
    )


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("shape", [(8, 16), (7, 9)])
def test_noise_channel_padding_and_crop(channels, shape):
    model = tiny(channels).eval()
    image = torch.randn(channels, *shape, requires_grad=True)
    h, w = shape
    padded = F.pad(image[None], (0, -w % 8, 0, -h % 8), mode="replicate")
    expected = model(torch.cat((padded, torch.full_like(padded[:, :1], 0.03)), 1))
    result = drunet.denoise(model, image, 0.03)
    torch.testing.assert_close(result, expected[0, :, :h, :w])
    assert result.shape == image.shape and not result.requires_grad


def test_checked_frozen_checkpoint_load(tmp_path, monkeypatch):
    model = tiny()
    path = tmp_path / "weights.pth"
    torch.save(model.state_dict(), path)
    constructor = drunet.DRUNet
    monkeypatch.setattr(drunet, "DRUNet", lambda c: constructor(c, (2, 4, 8, 16), 2))
    with pytest.raises(ValueError, match="checksum"):
        drunet.load_drunet(path, expected_sha256="wrong")
    loaded = drunet.load_drunet(path, expected_sha256=sha256(path))
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    image = torch.randn(1, 2, 8, 8)
    torch.testing.assert_close(loaded(image), model(image))
    torch.save({}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        drunet.load_drunet(path, expected_sha256=sha256(path))


@pytest.mark.parametrize(
    "settings", [{"channels": 2}, {"widths": (2, 4)}, {"widths": (0, 2, 4, 8)}, {"blocks": 1}]
)
def test_invalid_architecture(settings):
    with pytest.raises(ValueError):
        drunet.DRUNet(**settings)


@pytest.mark.parametrize(
    "image,sigma",
    [
        (torch.ones(8, 8), 0.03),
        (torch.ones(3, 8, 8), 0.03),
        (torch.ones(1, 0, 8), 0.03),
        (torch.ones(1, 8, 8, dtype=torch.long), 0.03),
        (torch.full((1, 8, 8), float("nan")), 0.03),
        (torch.ones(1, 8, 8), float("nan")),
        (torch.ones(1, 8, 8), -1),
        (torch.ones(1, 8, 8, dtype=torch.float64), 0.03),
    ],
)
def test_invalid_denoiser_inputs(image, sigma):
    with pytest.raises(ValueError):
        drunet.denoise(tiny(), image, sigma)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires actual MPS")
def test_mps_drunet_parity_and_device_guard():
    cpu = tiny().eval()
    mps = tiny().eval().to("mps")
    mps.load_state_dict(cpu.state_dict())
    image = torch.rand(1, 17, 19)
    with pytest.raises(ValueError, match="device"):
        drunet.denoise(mps, image, 0.03)
    torch.testing.assert_close(
        drunet.denoise(cpu, image, 0.03),
        drunet.denoise(mps, image.to("mps"), 0.03).cpu(),
        atol=2e-5,
        rtol=2e-5,
    )


def test_gamma_denoise_identity_net_round_trips_and_feeds_sigma_map():
    from gyrorestore.drunet import GAMMA_SIGMA_CAP, gamma_denoise

    seen = {}

    def net(x):  # identity on the image channels; records the noise map
        seen["s"] = x[:, 3:]
        return x[:, :3]

    image = torch.rand(3, 13, 21) * 0.9 + 0.05
    out = gamma_denoise(net, image, 5 / 255, sigma_map=True)
    assert out.shape == image.shape
    torch.testing.assert_close(out, image, rtol=1e-4, atol=1e-5)
    s = seen["s"][0, 0, :13, :21]
    want = (5 / 255 / 2.2 * image.mean(0) ** (1 / 2.2 - 1)).clamp(max=GAMMA_SIGMA_CAP)
    torch.testing.assert_close(s, want)
    gamma_denoise(net, image, 5 / 255, sigma_map=False)
    assert torch.allclose(seen["s"], seen["s"].flatten()[0])


def test_gamma_denoise_passthrough_adds_back_out_of_range():
    from gyrorestore.drunet import GAMMA_EPS, gamma_denoise

    def net(x):
        return x[:, :3]

    image = torch.tensor([-0.2, 0.0005, 0.5, 1.3]).view(1, 1, 4).expand(3, 8, 4).contiguous()
    base = gamma_denoise(net, image, 5 / 255, sigma_map=False)
    high = gamma_denoise(net, image, 5 / 255, sigma_map=False, passthrough="high")
    both = gamma_denoise(net, image, 5 / 255, sigma_map=False, passthrough="both")
    torch.testing.assert_close(high, image.clamp(min=GAMMA_EPS), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(both, image, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(base[..., :3], high[..., :3])


def test_sigma_u_quantiles_reproduce_the_scalar_sigma_u_and_differentiate():
    from gyrorestore.drunet import (
        GAMMA,
        GAMMA_EPS,
        GAMMA_SIGMA_CAP,
        sigma_u_from_quantiles,
        sigma_u_quantiles,
    )

    z = torch.rand(3, 120, 160, generator=torch.Generator().manual_seed(0)) ** 3
    q = sigma_u_quantiles(z)
    m = z.clamp(min=GAMMA_EPS).mean(0) ** (1 / GAMMA - 1)
    for s in (10, 49, 140):
        exact = float((s / 255 / GAMMA * m).clamp(max=GAMMA_SIGMA_CAP).mean())
        got = float(sigma_u_from_quantiles(q, torch.tensor(s / 255)))
        assert abs(got / exact - 1) < 1e-3
    sigma = torch.tensor([0.1, 0.2], requires_grad=True)
    sigma_u_from_quantiles(q.expand(2, -1), sigma).sum().backward()
    assert sigma.grad.shape == (2,) and (sigma.grad >= 0).all()
