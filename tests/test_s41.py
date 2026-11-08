"""Output isolation must hold exactly, including gradients."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s41_component_ablation import SelectedOutputs  # noqa: E402


def test_selected_outputs_zero_excluded_values_and_gradients():
    class Head(torch.nn.Module):
        def with_scale(self, value):
            return value, value[:, 0]

    pred = torch.ones(1, 10, requires_grad=True)
    value, scale = SelectedOutputs(Head(), (0,)).with_scale(pred)
    assert value[0, 0] == 1
    assert torch.count_nonzero(value[:, 1:]) == 0
    assert scale[0] == 1
    value.sum().backward()
    assert pred.grad[0, 0] == 1
    assert torch.count_nonzero(pred.grad[:, 1:]) == 0
