"""019 §32 ChainLightningModule: modes, freezing, the anchor-weight rule, a runner fit."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import pytest
import torch
from ml_collections import ConfigDict
from torch import Tensor
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).parent))
from test_chain import TINY  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.training.callbacks.aux_weight import AuxWeightCalibration, calibrate  # noqa: E402
from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule  # noqa: E402
from gyrorestore.training.runners import training_runner  # noqa: E402

S = 32
_M = "gyrorestore.training.metrics.chain"


@dataclass
class Batch:
    """A stand-in for datasets.chain.ChainBatch with every field the module reads."""

    inputs_h: Tensor
    inputs_hp: Tensor
    sigma_n: Tensor
    gyro: Tensor
    recipe: Tensor
    table_l1: Tensor
    y: Tensor
    sharp: Tensor
    support: Tensor
    light: Tensor
    valid: Tensor
    ops: list
    sigma_u_q: Tensor
    s1: Tensor
    z1: Tensor
    r1: Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(
            **{
                f.name: (v.to(device) if isinstance(v := getattr(self, f.name), Tensor) else v)
                for f in fields(self)
            }
        )


def _op() -> MotionBlur:
    hom = torch.eye(3).repeat(3, 1, 1)
    hom[:, 0, 2] = torch.tensor([-1.0, 0.0, 1.0])
    return MotionBlur(hom, torch.full((3,), 1 / 3), (S, S))


def batch(n: int = 2, seed: int = 0) -> Batch:
    g = torch.Generator().manual_seed(seed)
    sharp = torch.rand(n, 3, S, S, generator=g)
    ops = [_op() for _ in range(n)]
    y = torch.stack([o.forward(x) for o, x in zip(ops, sharp, strict=True)]).clamp(0, 1)
    rand = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    return Batch(
        rand(n, 9, 32, 32),
        rand(n, 9, 32, 32),
        torch.full((n,), 0.02),
        torch.randn(n, 3, 64, generator=g),
        torch.randn(n, 10, generator=g),
        rand(n, 9, 7),
        y,
        sharp,
        torch.ones(n, S, S, dtype=torch.bool),
        torch.zeros(n, 1, S, S),
        torch.ones(n, 1, S, S),
        ops,
        rand(n, 16) + 0.5,
        y.clone(),
        y.clone(),
        torch.zeros(n, 3, S, S),
    )


class Data(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, i: int) -> int:
        return i

    @staticmethod
    def collate_fn(items: list[int]) -> Batch:
        return batch(len(items), seed=items[0])


def config(mode: str, freeze: tuple[str, ...] = ("drunet",)) -> ConfigDict:
    cfg = ConfigDict()
    cfg.lightning_module = (
        "gyrorestore.training.lightning_modules.chain_module:ChainLightningModule"
    )
    cfg.model = ConfigDict(TINY)
    cfg.chain = ConfigDict({"mode": mode, "cg_steps": 5})
    cfg.loss = ConfigDict({"weights": {"image_l1": 1.0, "recipe_mse": 1.0, "table_l1": 1.0}})
    cfg.finetune = ConfigDict({"freeze_modules": list(freeze)})
    cfg.metrics = [{"name": n, "cls": f"{_M}:{n}"} for n in ("VarianceExplained", "PSNR")]
    cfg.metrics.append({"name": "params", "cls": f"{_M}:ParamStats", "params": {"key": "params_h"}})
    cfg.training = ConfigDict(
        {
            "max_epochs": 1,
            "monitor": "val/loss/total",
            "optim": {"cls": "torch.optim:AdamW", "lr": 1e-3},
        }
    )
    data = f"{__name__}:Data"
    cfg.data = ConfigDict(
        {
            "train": {"cls": data, "batch_size": 2, "batches_per_epoch": 2},
            "val": {"cls": data, "batch_size": 2},
        }
    )
    return cfg


@pytest.mark.parametrize(
    "mode,terms",
    [
        ("recipe", {"recipe_mse"}),
        ("predictor", {"table_l1"}),
        ("refiner", {"image_l1"}),
        ("joint", {"image_l1", "table_l1"}),
    ],
)
def test_each_mode_trains_its_terms(mode: str, terms: set[str]):
    m = ChainLightningModule(config(mode))
    logged = {}
    m.log = lambda name, value, **_: logged.__setitem__(name, float(value))
    loss = m.training_step(batch(), 0)
    loss.backward()
    assert {k.split("/")[-1] for k in logged if k.startswith("train/loss/")} == terms | {"total"}
    trained = {n.split(".")[1] for n, p in m.named_parameters() if p.grad is not None}
    want = {
        "recipe": {"recipe"},
        "predictor": {"predictor"},
        "refiner": {"refiner"},
        "joint": {"predictor", "refiner"},
    }[mode]
    assert trained == want


def test_frozen_modules_get_no_grad_and_stay_eval():
    m = ChainLightningModule(config("joint", freeze=("drunet", "predictor"))).train()
    assert not m.model.predictor.training and not m.model.drunet.training
    m.training_step(batch(), 0).backward()
    assert all(p.grad is None for p in m.model.predictor.parameters())
    assert any(p.grad is not None for p in m.model.refiner.parameters())


def test_anchor_weight_is_ten_percent_of_image_loss():
    m = ChainLightningModule(config("joint"))
    loader = [batch(seed=s) for s in range(3)]
    means = calibrate(m, loader, ("table_l1",), 3)
    w = 0.1 * means["image_l1"] / means["table_l1"]
    trainer = type("T", (), {"train_dataloader": loader, "default_root_dir": "/tmp/aux-test"})()
    AuxWeightCalibration(("table_l1",), 0.1, 3).on_train_start(trainer, m)
    assert m.loss_weights["table_l1"] == pytest.approx(w)
    assert m.loss_fns["chain"].weights["table_l1"] == pytest.approx(w)
    rec = json.loads(Path("/tmp/aux-test/aux_weights.json").read_text())
    assert rec["weights"]["table_l1"] == pytest.approx(w)


def test_unknown_mode_and_weight_typos_fail():
    with pytest.raises(ValueError, match="mode"):
        ChainLightningModule(config("everything"))
    cfg = config("joint")
    cfg.loss.weights = {"image_l1": 1.0, "recipe_mse": 1.0, "table_l1x": 1.0}
    with pytest.raises(ValueError, match="unknown"):
        ChainLightningModule(cfg)


def test_runner_fits_the_joint_mode(tmp_path: Path):
    record = training_runner.run(config("joint"), tmp_path, device="cpu")
    assert record["selection"]["last_step"] == 2
    assert Path(record["selection"]["best_path"]).exists()
