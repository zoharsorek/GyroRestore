import torch

from gyrorestore import artefacts


def translation_path(dx_total, n=11):
    h = torch.eye(3).repeat(n, 1, 1).double()
    h[:, 0, 2] = torch.linspace(0, dx_total, n)
    return h


def scene():
    torch.manual_seed(0)
    img = torch.full((3, 128, 128), 0.2)
    img[:, :, 40:] = 0.6
    img[:, 60:90, 80:100] = 0.9
    return img


def test_echo_flags_ghosts_and_not_blur():
    clean = scene()
    ghost = 0.65 * clean + 0.35 * torch.roll(clean, 10, dims=2)
    blur = sum(torch.roll(clean, s, dims=2) for s in range(-6, 7)) / 13
    path = translation_path(14)
    e_clean = artefacts.echo_ratio(clean, path)["echo"]
    e_ghost = artefacts.echo_ratio(ghost, path)["echo"]
    e_blur = artefacts.echo_ratio(blur, path)
    assert e_ghost > e_clean + 0.1
    assert e_blur["echo"] >= e_clean  # less gradient does not buy a lower (better) echo
    assert e_blur["grad_energy"] < artefacts.echo_ratio(clean, path)["grad_energy"]


def test_echo_ignores_tiles_without_motion():
    assert artefacts.echo_ratio(scene(), translation_path(1))["echo"] == 0.0


def test_ripple_flags_oscillation_in_flat_regions():
    torch.manual_seed(1)
    y = scene() + 0.01 * torch.randn(3, 128, 128)
    smooth = scene()
    ripple = scene() + 0.05 * torch.sin(torch.arange(128.0) * 2.0)[None, None, :]
    assert artefacts.ripple_ratio(ripple, y) > 3 * artefacts.ripple_ratio(smooth, y)
