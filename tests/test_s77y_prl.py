import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s77y_prl import prl_stage  # noqa: E402


class Identity:
    forward = staticmethod(lambda z: z)
    adjoint = staticmethod(lambda r: r)


def test_penalised_rl_limits():
    y = torch.rand(3, 8, 8) + 0.1
    m3 = torch.ones_like(y)
    m3[:, :, 0] = 0  # a column without data
    v = torch.full_like(y, 0.5)
    a = Identity.adjoint(m3)
    z, _ = prl_stage(v, y, Identity, m3, v, beta=1e-9, s=1.0, a=a)
    assert (z - y)[:, :, 1:].abs().max() < 1e-5  # β → 0: plain RL's fixed point (H = I: y)
    z, _ = prl_stage(v, y, Identity, m3, v, beta=1.0, s=1.0, a=a)
    assert (z - v)[:, :, 0].abs().max() == 0  # no data: the denoiser output, as CG
    b = 1 - v
    closed = (-b + torch.sqrt(b * b + 4 * y)) / 2  # argmin z − y log z + ½(z − v)²
    assert (z - closed)[:, :, 1:].abs().max() < 1e-5
