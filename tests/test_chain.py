"""019 §32 ChainModel: identity at init, the 1-stage pipeline vs restore_pnp, gradients, refiner."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from test_s30_table import _sigma_n, _toy  # noqa: E402

from gyrorestore.chain import ChainModel  # noqa: E402
from gyrorestore.drunet import GAMMA, GAMMA_EPS  # noqa: E402

TINY = {
    "recipe": {"widths": (4, 4, 4, 4), "gyro_width": 8, "hidden": 8},
    "predictor": {"widths": (4, 4, 4, 4), "hidden": 8},
    "refiner": {**r27.ARCH1},
    "drunet": {"widths": (4, 8, 8, 8), "blocks": 2},
}


def _model(dru: torch.nn.Module) -> ChainModel:
    m = ChainModel.from_config(TINY)
    m.drunet = dru.requires_grad_(False)
    return m


def _quantiles(s0: torch.Tensor) -> torch.Tensor:
    """Every pixel of the z^(1/γ − 1) map: the exact σ_u."""
    return (s0.clamp(min=GAMMA_EPS).mean(0) ** (1 / GAMMA - 1)).flatten()


def test_zero_init_heads_are_the_identity():
    m = ChainModel.from_config(TINY)
    maps, sn = torch.rand(2, 9, 32, 32), torch.full((2,), 0.02)
    assert torch.equal(m.predict_recipe(maps, sn, torch.randn(2, 3, 64)), torch.zeros(2, 10))
    log_s, log_c = m.predict_params(maps, sn)
    assert torch.allclose(log_s.exp(), torch.full((2,), 49.0)) and torch.allclose(
        log_c, torch.zeros(2)
    )


def test_restore_matches_restore_pnp_node():
    y, op, support, dru = _toy(1)
    sn = _sigma_n(y, support)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    for s, c in ((49, 1.0), (35, 0.35)):
        want = tab.node(y, op, support, dru, sn, s, c, s0)
        with torch.no_grad():
            z1, _ = m.restore(
                y,
                op,
                torch.from_numpy(support),
                torch.tensor(sn),
                torch.tensor(float(s)),
                torch.tensor(c),
                _quantiles(s0),
                300,
            )
        assert (z1 - want).abs().max() < 1e-6, (s, c)


def test_gradients_reach_sigma_and_c_but_not_drunet():
    y, op, support, dru = _toy(2)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    sigma, c = torch.tensor(49.0, requires_grad=True), torch.tensor(0.6, requires_grad=True)
    z1, _ = m.restore(
        y, op, torch.from_numpy(support), torch.tensor(0.02), sigma, c, _quantiles(s0), 40
    )
    z1.mean().backward()
    for g in (sigma.grad, c.grad):
        assert g is not None and torch.isfinite(g) and g != 0
    assert all(p.grad is None for p in m.drunet.parameters())


def test_refine_is_the_r27_e1_refiner():
    torch.manual_seed(0)
    old = r27.Refiner1()
    for p in old.parameters():
        torch.nn.init.normal_(p, std=0.05)  # the zero-init outro would make any two heads equal
    m = ChainModel.from_config(TINY)
    m.refiner.load_state_dict(old.head.state_dict())
    b = {k: torch.rand(2, 3, 32, 32) for k in ("s1", "z1", "r1")}
    b |= {"light": torch.rand(2, 1, 32, 32).round(), "valid": torch.ones(2, 1, 32, 32)}
    with torch.no_grad():
        assert torch.equal(m.refine(b["s1"], b["z1"], b["r1"], b["light"], b["valid"]), old(b))


def test_drunet_stays_eval_in_train_mode():
    m = ChainModel.from_config(TINY).train()
    assert m.recipe.training and not m.drunet.training
