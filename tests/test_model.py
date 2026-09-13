import pytest
import torch

from gyrorestore.model import UnrolledRestorer
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise


def test_identity_fixed_point_and_serialization():
    image = torch.rand(1, 5, 6)
    op = MotionBlur(torch.eye(3)[None], torch.ones(1), (5, 6))
    model = UnrolledRestorer(width=4, stages=2, cg_steps=4)
    noise = LowRankNoise(torch.ones_like(image))
    torch.testing.assert_close(model(image, op, noise), image)
    copy = UnrolledRestorer(width=4, stages=2, cg_steps=4)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy(image, op, noise), model(image, op, noise), rtol=0, atol=0)


def test_learning_gradients_and_operator_dependence(motion_case):
    op = MotionBlur(
        motion_case.homographies.float(), motion_case.weights.float(), motion_case.shape
    )
    sharp = torch.rand(1, *op.shape)
    observed = op.forward(sharp)
    noise = LowRankNoise(torch.ones_like(sharp) * 0.01, mask=op.mask[None])
    model = UnrolledRestorer(width=4, stages=1, cg_steps=6, initial_beta=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        restored = model(observed, op, noise)
        loss = (restored - sharp).square().mean()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.95 * losses[0]
    identity = MotionBlur(torch.eye(3)[None], torch.ones(1), op.shape, mask=op.mask)
    assert not torch.allclose(model(observed, identity, noise), model(observed, op, noise))
    assert model.raw_beta.grad.abs().sum() > 0
    assert model.prior[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kwargs", [{"width": 0}, {"channels": 0}, {"stages": 0}, {"cg_steps": 0}, {"initial_beta": -1}]
)
def test_invalid_model(kwargs):
    with pytest.raises(ValueError):
        UnrolledRestorer(**kwargs)


def test_invalid_channels():
    model = UnrolledRestorer()
    with pytest.raises(ValueError):
        model(torch.ones(2, 4, 4), None, None)


@pytest.mark.parametrize("algorithm", ["hqs", "pg", "image", "conditioned"])
def test_algorithms_fixed_point_diagnostics_and_trainability(algorithm):
    from gyrorestore.synthetic import make_example

    model = UnrolledRestorer(width=4, stages=2, cg_steps=3, initial_beta=10000, algorithm=algorithm)
    sample = make_example(9, size=12)
    noise = sample.noise(sample.observed, "none")
    result, diagnostics = model(sample.observed, sample.operator, noise, diagnostics=True)
    assert len(diagnostics) == 2 and all(d["algorithm"] == algorithm for d in diagnostics)
    if algorithm == "hqs":
        assert all("converged" in d and d["iterations"] <= 3 for d in diagnostics)
    else:
        assert all(d["iterations"] == 0 for d in diagnostics)
    (result - sample.sharp).square().mean().backward()
    assert model.prior[-1].weight.grad.abs().sum() > 0
    op = MotionBlur(torch.eye(3)[None], torch.ones(1), (12, 12))
    torch.testing.assert_close(model(sample.sharp, op, noise), sample.sharp, atol=1e-5, rtol=1e-5)


def test_invalid_algorithm():
    with pytest.raises(ValueError, match="algorithm"):
        UnrolledRestorer(algorithm="unknown")


def test_masked_data_term_preserves_constant_image_boundaries(motion_case):
    op = MotionBlur(
        motion_case.homographies.float(), motion_case.weights.float(), motion_case.shape
    )
    observed = torch.ones(1, *op.shape)
    noise = LowRankNoise(torch.ones_like(observed), mask=op.mask[None])
    model = UnrolledRestorer(width=4, stages=2, cg_steps=4)
    torch.testing.assert_close(model(observed, op, noise), observed, atol=1e-6, rtol=0)
