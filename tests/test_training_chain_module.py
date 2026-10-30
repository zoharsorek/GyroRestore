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
from gyrorestore.training.lightning_modules.chain_module import (  # noqa: E402
    CG_WINDOW,
    CGConvergenceError,
    ChainLightningModule,
)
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

    def __len__(self) -> int:
        return len(self.sigma_n)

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
    cfg.chain = ConfigDict({"mode": mode, "cg_steps": 300})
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


def test_anchor_callbacks_resume_their_state_without_recalibrating(tmp_path: Path, monkeypatch):
    """A resume from last.ckpt restores the warm start's anchor weights and the switch state."""
    from gyrorestore.training.callbacks import aux_weight

    first = AuxWeightCalibration(("table_l1",), 0.1, 3)
    first.weights = {"table_l1": 0.25}
    switch = aux_weight.TableAnchorSwitch()
    switch.streak, switch.off_at = 2, 140
    monkeypatch.setattr(aux_weight, "calibrate", lambda *_: pytest.fail("recalibrated"))
    m = ChainLightningModule(config("joint"))
    trainer = type("T", (), {"train_dataloader": [], "default_root_dir": str(tmp_path)})()
    resumed = AuxWeightCalibration(("table_l1",), 0.1, 3)
    resumed.load_state_dict(first.state_dict())
    resumed.on_train_start(trainer, m)
    assert m.loss_weights["table_l1"] == 0.25
    again = aux_weight.TableAnchorSwitch()
    again.load_state_dict(switch.state_dict())
    again.on_train_start(trainer, m)
    assert (again.streak, again.off_at) == (2, 140) and m.loss_weights["table_l1"] == 0.0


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


def test_checkpoints_exclude_the_pinned_drunet_and_nothing_else(tmp_path: Path):
    record = training_runner.run(config("predictor"), tmp_path, device="cpu")
    ckpt = torch.load(record["selection"]["best_path"], map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    assert state and not any(k.startswith("model.drunet.") for k in state)
    m = ChainLightningModule(config("predictor"))
    training_runner.load_weights(m, state, m.checkpoint_excluded)  # the runner's eval load
    m.on_load_checkpoint({"state_dict": dict(state)})  # Lightning's ckpt_path load refills
    torch.testing.assert_close(m.model.predictor.state_dict(), {
        k[len("model.predictor."):]: v for k, v in state.items()
        if k.startswith("model.predictor.")})  # fmt: skip
    broken = {k: v for k, v in state.items() if not k.startswith("model.predictor.head")}
    with pytest.raises(RuntimeError, match="lacks"):
        training_runner.load_weights(ChainLightningModule(config("predictor")), broken,
                                     ("model.drunet.",))  # fmt: skip
    with pytest.raises(RuntimeError, match="mismatch"):
        ChainLightningModule(config("predictor")).on_load_checkpoint({"state_dict": broken})


def test_merged_heads_warm_start_the_joint_module(tmp_path: Path):
    from gyrorestore.training.merge import merge_heads, write_merged

    paths = {}
    for i, (head, mode) in enumerate(
        (("recipe", "recipe"), ("predictor", "predictor"), ("refiner", "refiner"))
    ):
        cfg = config(mode)
        cfg.model.init_seed = 10 + i  # distinct weights per source
        m = ChainLightningModule(cfg)
        state = {k: v for k, v in m.state_dict().items() if not k.startswith("model.drunet.")}
        torch.save({"state_dict": state}, tmp_path / f"{head}.ckpt")
        paths[head] = tmp_path / f"{head}.ckpt"
    out = write_merged(paths, tmp_path / "merged.ckpt")
    joint = ChainLightningModule(config("joint"))
    state = torch.load(out, weights_only=False)["state_dict"]
    training_runner.load_weights(joint, state, joint.checkpoint_excluded)
    for head, path in paths.items():
        src = torch.load(path, weights_only=False)["state_dict"]
        for k, v in src.items():
            if k.startswith(f"model.{head}."):
                assert torch.equal(joint.state_dict()[k], v), k
    only = {k: v for k, v in state.items() if k.startswith("model.predictor.")}
    torch.save({"state_dict": only}, tmp_path / "only.ckpt")
    with pytest.raises(KeyError, match="model.recipe"):
        merge_heads({"recipe": tmp_path / "only.ckpt"})


def test_run_record_has_peak_memory_and_cg_steps(tmp_path: Path):
    training_runner.run(config("joint"), tmp_path, device="cpu")
    res = json.loads((tmp_path / "run.json").read_text())["resources"]
    assert res["cg_steps"] == 300 and res["peak_rss_bytes"] > 0 and res["peak_cuda_bytes"] is None


def test_a_capped_forward_solve_aborts_the_run():
    cfg = config("joint")
    cfg.chain.cg_steps = 1
    m = ChainLightningModule(cfg)
    m.log = lambda *a, **k: None
    with pytest.raises(CGConvergenceError, match="forward"):
        m.training_step(batch(), 0)


def test_more_than_one_failed_step_in_a_window_aborts():
    m = ChainLightningModule(config("joint"))
    m.log = lambda *a, **k: None
    ok = {"forward_converged": True, "refine_converged": True, "adjoint_converged": True}

    def step(failed: bool) -> None:
        m.model.cg_stats[:] = [{**ok, "adjoint_converged": not failed}]
        m.on_train_batch_end(None, None, 0)

    step(True)
    for _ in range(CG_WINDOW - 1):  # the first failure leaves the window after 100 steps
        step(False)
    step(True)  # one failure per 100 steps: allowed
    with pytest.raises(CGConvergenceError, match="2 of the last 100"):
        step(True)


def test_run_record_has_the_solver_settings_and_flags_a_low_forward_cap(tmp_path: Path):
    from gyrorestore.chain import GRAD_RTOL

    cfg = config("predictor")
    cfg.chain.cg_steps = 5
    training_runner.run(cfg, tmp_path, device="cpu")
    solver = json.loads((tmp_path / "run.json").read_text())["solver"]
    assert solver["mechanics_only"] and solver["forward_cap"] == 5 and solver["adjoint_cap"] == 600
    assert solver["backward_rtol"]["float32"] == GRAD_RTOL[torch.float32]
    training_runner.run(config("predictor"), tmp_path / "full", device="cpu")
    assert not json.loads((tmp_path / "full" / "run.json").read_text())["solver"]["mechanics_only"]
