"""Full-chain identity, branch isolation, gradients and checkpoint round trips."""

import copy

import pytest
import torch
from torch import nn

from gyrorestore import hprime
from gyrorestore.chain import ChainModel
from gyrorestore.operator import MotionBlur
from gyrorestore.pma_chain import ARMS, DualPMAChain, ExposurePMA


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.97), requires_grad=False)

    def forward(self, image):
        return self.scale * image[:, :3]


def fixture(monkeypatch, light=False, noise=True):
    torch.manual_seed(56)
    chain = ChainModel.from_config(
        dict(
            recipe=dict(widths=(4, 4, 4, 4), gyro_width=8, hidden=8),
            predictor=dict(widths=(4, 4, 4, 4), hidden=8, recipe_dim=10, init=(25.0, 0.35)),
            refiner=dict(
                width=4, encoder=(1,), decoder=(1,), middle=1, channels=11 if light else 10
            ),
            drunet=dict(widths=(4, 8, 8, 8), blocks=2),
            noise_map=noise,
            refiner_light=light,
        )
    )
    chain.drunet = Denoiser()
    nn.init.normal_(chain.refiner.outro.weight, std=0.01)

    def poses(geometry, pred):
        h = torch.eye(3).repeat(3, 1, 1)
        h[:, 0, 2] = torch.tensor([0.15, 0.35, 0.65]) + 0.01 * pred[0]
        h[:, 1, 2] = torch.tensor([0.25, 0.45, 0.55])
        return h, torch.tensor([0.25, 0.5, 0.25])

    monkeypatch.setattr(hprime, "poses", poses)
    item = dict(
        geometry=None,
        y=torch.rand(3, 17, 19) * 0.8 + 0.1,
        light=torch.zeros(1, 17, 19),
        inputs_h=torch.rand(9, 32, 32),
        sigma_n=torch.tensor(0.03),
        gyro=torch.randn(3, 64),
        sigma_u_q=torch.ones(101),
    )
    return chain, item


@pytest.mark.parametrize("light,noise", [(False, False), (True, True)])
def test_original_parity_and_four_arms(monkeypatch, light, noise):
    chain, item = fixture(monkeypatch, light, noise)
    with torch.no_grad():
        pred = chain.predict_recipe(
            item["inputs_h"][None], item["sigma_n"][None], item["gyro"][None]
        )
        ls, lc = chain.predict_params(item["inputs_h"][None], item["sigma_n"][None], pred)
        h, w = hprime.poses(None, pred[0])
        op = MotionBlur(h, w, (17, 19))
        z, s = chain.restore(
            item["y"],
            op,
            op.mask,
            item["sigma_n"],
            ls[0].exp(),
            lc[0].exp(),
            item["sigma_u_q"],
            300,
        )
        residual = op.adjoint(op.forward(s) - item["y"])
        expected = chain.refine(
            s[None], z[None], residual[None], item["light"][None], op.mask[None, None].float()
        )
        for arm in ARMS:
            model = DualPMAChain(copy.deepcopy(chain), arm, cell=8)
            out = model(item)
            torch.testing.assert_close(out["final"], expected, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(out["alpha"], w[:, None, None].expand(3, 17, 19))
            assert out["stats"]["forward_converged"]
            assert not model.train().chain.drunet.training


def test_active_branches_receive_gradients_and_reload(monkeypatch, tmp_path):
    chain, item = fixture(monkeypatch)
    model = DualPMAChain(chain, "both", cell=8)
    # After the zero heads open, gradients must reach the attention encoders too.
    nn.init.normal_(model.description_stem.weight, std=0.02)
    nn.init.normal_(model.reweighter.score[-1].weight, std=0.1)
    out = model(item)
    out["final"].square().mean().backward()
    assert all(
        out["stats"][k] for k in ("forward_converged", "refine_converged", "adjoint_converged")
    )
    for module in (
        chain.recipe,
        chain.predictor,
        chain.refiner,
        model.descriptor,
        model.descriptor.pool,
        model.description_stem,
        model.reweighter.encoder,
        model.reweighter.encoder.pool,
        model.reweighter.score,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    assert chain.drunet.scale.grad is None
    assert out["scores"].abs().max() <= model.reweighter.bound
    torch.testing.assert_close(out["alpha"].sum(0), torch.ones(17, 19))
    path = tmp_path / "state.pt"
    torch.save(model.state_dict(), path)
    reloaded = DualPMAChain(copy.deepcopy(chain), "both", cell=8)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(reloaded(item)["final"], out["final"], rtol=0, atol=0)
        model.arm = "describe"
        desc = model(item)
        torch.testing.assert_close(
            desc["alpha"], torch.tensor([0.25, 0.5, 0.25])[:, None, None].expand(3, 17, 19)
        )
        model.arm = "reweight"
        weight = model(item)
        torch.testing.assert_close(weight["alpha"], out["alpha"])
        assert not torch.equal(weight["final"], out["final"])


def test_zero_masses_and_invalid_inputs(monkeypatch):
    chain, item = fixture(monkeypatch)
    with pytest.raises(ValueError):
        DualPMAChain(chain, "unknown")
    with pytest.raises(ValueError):
        DualPMAChain(chain, cell=0)
    with pytest.raises(ValueError):
        ExposurePMA(bound=0)
    h, w = hprime.poses(None, torch.zeros(10))
    w[1] = 0
    pma = ExposurePMA()
    alpha, _ = pma(h, w, item["y"], (1, 1))
    assert not alpha[1].any()
    torch.testing.assert_close(alpha.sum(0), torch.ones(17, 19))
    item["light"].fill_(1)
    with pytest.raises(ValueError, match="empty live"):
        DualPMAChain(chain)(item)
