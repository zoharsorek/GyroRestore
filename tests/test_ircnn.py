"""Published source integrity, bank selection and immutable stage loading."""

import json

import numpy as np
import pytest
import torch

from gyrorestore import ircnn as i


def test_original_source_and_strict_bank(tmp_path, monkeypatch):
    origin = json.loads((i.VENDOR / "ORIGIN.json").read_text())
    for name, digest in origin["files"].items():
        assert i.sha256(i.VENDOR / name) == digest
    model = i.original_definitions()()
    path = tmp_path / "bank.pt"
    torch.save({"0": model.state_dict()}, path)
    with pytest.raises(ValueError, match="checkpoint checksum"):
        i.load_stages(path, [2 / 255])
    monkeypatch.setattr(i, "CHECKPOINT_SHA256", i.sha256(path))
    stages = i.load_stages(path, [2 / 255, 2 / 255])
    assert stages[0] is not stages[1]
    assert not any(p.requires_grad for p in stages.parameters())
    x = torch.rand(1, 1, 16, 16, requires_grad=True)
    torch.testing.assert_close(stages[0](x), model(x))
    stages[1](stages[0](x)).sum().backward()
    assert x.grad.isfinite().all()
    (tmp_path / "basicblock.py").write_text("changed")
    (tmp_path / "ORIGIN.json").write_text(json.dumps(origin))
    monkeypatch.setattr(i, "VENDOR", tmp_path)
    with pytest.raises(ValueError, match="source checksum"):
        i.original_definitions()


@pytest.mark.parametrize("levels", [[], [np.nan], [0], [51 / 255]])
def test_noise_schedule_rejection(levels):
    with pytest.raises(ValueError):
        i.load_stages("unused", levels)


def test_optional_released_bank_fft_and_mps():
    import os

    from gyrorestore.motion_field import from_exposure
    from gyrorestore.operator import MotionBlur
    from gyrorestore.penalty import PenaltyHQS
    from gyrorestore.pnp import schedule
    from gyrorestore.synthetic import make_example

    checkpoint = os.environ.get("IRCNN_CHECKPOINT")
    if checkpoint is None:
        pytest.skip("external published bank: set IRCNN_CHECKPOINT")
    rhos, levels = schedule(0.01, 8)
    model = PenaltyHQS(i.load_stages(checkpoint, levels), rtol=1e-10).double()
    namespace = {"__name__": "original_sisr"}
    exec(
        compile((i.VENDOR / "utils_sisr.py").read_text(), str(i.VENDOR / "utils_sisr.py"), "exec"),
        namespace,
    )

    class Circular:
        shape = (16, 16)
        mask = torch.ones(16, 16, dtype=torch.bool)

        def forward(self, x):
            return 0.9 * x + 0.05 * torch.roll(x, 1, -1) + 0.05 * torch.roll(x, -1, -1)

        adjoint = forward

    image = torch.rand(1, 16, 16, dtype=torch.float64)
    kernel = torch.tensor([[[[0.05, 0.9, 0.05]]]], dtype=torch.float64)
    terms = namespace["pre_calculate"](image[None], kernel, 1)
    reference = image[None]
    with torch.no_grad():
        for rho, denoiser in zip(rhos, model.denoisers, strict=True):
            reference = denoiser(namespace["data_solution"](reference, *terms, float(rho), 1))
        torch.testing.assert_close(model(image, Circular()), reference[0], atol=1e-6, rtol=0)
    model = model.float()
    example = make_example(79999, size=16)
    op = from_exposure(
        example.times.numpy(),
        example.gyro.numpy(),
        example.intrinsics.numpy(),
        (16, 16),
        0.01,
        0.05,
    ).operator()
    model.rtol = 1e-5
    result = model(example.observed, op)
    result.square().mean().backward()
    assert model.theta.grad.isfinite().all() and model.theta.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.denoisers.parameters())
    if torch.backends.mps.is_available():
        accelerated = PenaltyHQS(i.load_stages(checkpoint, levels, device="mps")).to("mps")
        mps_op = MotionBlur(
            op.homographies.to("mps"), op.weights.to("mps"), op.shape, mask=op.mask.to("mps")
        )
        output = accelerated(example.observed.to("mps"), mps_op)
        output.square().mean().backward()
        torch.testing.assert_close(output.cpu(), result, atol=1e-4, rtol=0)
        torch.testing.assert_close(
            accelerated.theta.grad.cpu(), model.theta.grad, atol=1e-3, rtol=0
        )
