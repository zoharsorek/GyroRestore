"""§36 loss contract: inactive calibration outputs must not affect the native field/loss."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s36_mps_feasibility import calibration, compare, native_prediction  # noqa: E402


def test_calibration_uses_seven_fields_and_independent_accuracy_metric():
    pred = torch.ones(1, 10, requires_grad=True)
    target = torch.zeros_like(pred)
    loss, mse = calibration(pred, torch.zeros(1), target)
    torch.testing.assert_close(loss, torch.tensor(6.5 / 7))
    torch.testing.assert_close(mse, torch.tensor(1.0))
    loss.backward()
    assert torch.equal(pred.grad[0, [4, 5, 6]], torch.zeros(3))
    torch.testing.assert_close(pred.grad[0, 0], torch.tensor(1 / 7))
    torch.testing.assert_close(pred.grad[0, 1], torch.tensor(2 / 7))
    field_pred = native_prediction(pred)
    assert torch.equal(field_pred[0, [4, 5, 6]], torch.zeros(3))


def test_parity_rejects_reversed_gradients_even_if_predictions_match():
    ref = {"loss": 1.0}
    arrays = {"pred": torch.ones(10), "grad": torch.tensor([1.0, 2.0])}
    assert compare(ref, ref, arrays, arrays)["pass"]
    bad = arrays | {"grad": -arrays["grad"]}
    assert not compare(ref, ref, arrays, bad)["pass"]
