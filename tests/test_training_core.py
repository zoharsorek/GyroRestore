"""The §32 training core: factory, builders, base module, config overrides, split, runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from ml_collections import ConfigDict
from torch import Tensor, nn
from torch.utils.data import Dataset

from gyrorestore.training.base import BaseLightningModule, WarmupCosine, param_groups
from gyrorestore.training.config import apply_overrides
from gyrorestore.training.dataloaders import SeededBudgetSampler
from gyrorestore.training.factory import build_from_cls_cfg, import_callable
from gyrorestore.training.losses import build_losses, check_weights
from gyrorestore.training.runners import training_runner
from gyrorestore.training.splits import group_split, split_record

_SCHED = "gyrorestore.training.base:WarmupCosine"


class ToyData(Dataset):
    """y = 2x + 1 with a fixed seed."""

    def __init__(self, n: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 1, generator=g)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        return self.x[i], 2 * self.x[i] + 1


class ToyModule(BaseLightningModule):
    """A two-part linear model, so param groups have something to split."""

    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        self.model = nn.ModuleDict({"a": nn.Linear(1, 1), "b": nn.Linear(1, 1)})
        self.loss_fns, self.loss_weights = build_losses(config.losses)
        self.optim_cfg, self.scheduler_cfg = config.training.optim, config.training.get("scheduler")

    def _step(self, batch: tuple[Tensor, Tensor], stage: str) -> Tensor:
        x, y = batch
        pred = self.model["b"](self.model["a"](x))
        terms = {name: fn(pred, y) for name, fn in self.loss_fns.items()}
        return self.log_terms(terms, self.loss_weights, stage, len(x))

    def training_step(self, batch: tuple[Tensor, Tensor], _: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], _: int) -> Tensor:
        return self._step(batch, "val")


def toy_config() -> ConfigDict:
    cfg = ConfigDict()
    cfg.seed = 3
    cfg.lightning_module = f"{__name__}:ToyModule"
    cfg.losses = [
        {"name": "l1", "cls": "torch.nn:L1Loss", "weight": 1.0},
        {"name": "mse", "cls": "torch.nn:MSELoss", "weight": 0.5},
    ]
    cfg.training = ConfigDict(
        {
            "max_epochs": 4,
            "monitor": "val/loss/total",
            "monitor_mode": "min",
            "optim": {"cls": "torch.optim:AdamW", "lr": 0.05},
            "scheduler": {"cls": _SCHED, "warmup": 2, "floor": 0.0},
        }
    )
    cfg.callbacks = [
        {
            "cls": "lightning.pytorch.callbacks:EarlyStopping",
            "params": {"monitor": "val/loss/total", "mode": "min", "patience": 50},
        }
    ]
    ds = f"{__name__}:ToyData"
    cfg.data = ConfigDict(
        {
            "train": {
                "cls": ds,
                "params": {"n": 64, "seed": 0},
                "batch_size": 8,
                "batches_per_epoch": 5,
            },
            "val": {"cls": ds, "params": {"n": 16, "seed": 1}, "batch_size": 16},
        }
    )
    return cfg


def test_factory_resolves_nested_attributes_and_forwards_kwargs():
    assert import_callable("torch.nn:functional.relu") is torch.nn.functional.relu
    layer = build_from_cls_cfg({"cls": "torch.nn:Linear", "out_features": 3}, 2)
    assert (layer.in_features, layer.out_features) == (2, 3)
    with pytest.raises(ValueError):
        import_callable("torch.nn.Linear")


def test_losses_and_weight_checks():
    fns, weights = build_losses(toy_config().losses)
    assert list(fns) == ["l1", "mse"] and weights == {"l1": 1.0, "mse": 0.5}
    with pytest.raises(ValueError, match="duplicate"):
        build_losses([{"name": "a", "cls": "torch.nn:L1Loss"}] * 2)
    assert check_weights({"a": 1, "b": 0}, ["a", "b"]) == {"a": 1.0, "b": 0.0}
    with pytest.raises(ValueError, match="unknown"):
        check_weights({"a": 1, "typo": 1}, ["a"])
    with pytest.raises(ValueError, match="without a weight"):
        check_weights({"a": 1}, ["a", "b"])


def test_param_groups_first_claim_wins_and_unclaimed_raises():
    m = ToyModule(toy_config())
    groups = param_groups(m, [{"modules": ("model.a",), "lr": 0.1}, {"modules": ()}])
    assert len(groups) == 2 and groups[0]["lr"] == 0.1 and len(groups[0]["params"]) == 2
    with pytest.raises(ValueError, match="no param group"):
        param_groups(m, [{"modules": ("model.a",)}])
    m.model["b"].requires_grad_(False)  # frozen parameters leave the optimizer
    assert sum(len(g["params"]) for g in param_groups(m, [{"modules": ()}])) == 2


def test_warmup_cosine_per_group():
    p = [nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))]
    opt = torch.optim.SGD([{"params": [p[0]], "lr": 1.0}, {"params": [p[1]], "lr": 0.1}])
    sched = WarmupCosine(opt, warmup=2, total=10, floor=0.0)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([0.5, 0.05])
    for _ in range(10):
        opt.step()
        sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([0.0, 0.0], abs=1e-9)


def test_overrides_parse_literals_index_lists_and_reject_typos():
    cfg = apply_overrides(toy_config(), ["losses.1.weight=2.0", "training.max_epochs=7"])
    assert cfg.losses[1]["weight"] == 2.0 and cfg.training.max_epochs == 7
    with pytest.raises(KeyError, match="no such key"):
        apply_overrides(toy_config(), ["training.max_epoch=7"])


def test_group_split_keeps_groups_whole_and_is_seeded():
    ids, groups = list(range(100)), [i // 4 for i in range(100)]
    train, val = group_split(ids, groups, 0.1, seed=0)
    assert not set(train) & set(val) and sorted(train + val) == ids
    assert 10 <= len(val) <= 13 and {i // 4 for i in val}.isdisjoint({i // 4 for i in train})
    assert group_split(ids, groups, 0.1, seed=0) == (train, val)
    assert split_record(train, val, seed=0)["val_sha256"] == split_record(train, val)["val_sha256"]


def test_budget_sampler_is_pinned_per_epoch():
    s = SeededBudgetSampler(10, 25, seed=1)
    a = list(s)
    assert len(a) == 25 and list(s) == a
    s.set_epoch(1)
    assert list(s) != a


def test_runner_fits_selects_best_and_records(tmp_path: Path):
    record = training_runner.run(toy_config(), tmp_path, device="cpu")
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert Path(sel["best_path"]).exists() and sel["monitor"] == "val/loss/total"
    assert 0 < sel["best_step"] <= sel["last_step"] == 20
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["seed"] == 3 and run["config"]["losses"][1]["weight"] == 0.5
    assert record["selection"] == sel
    again = training_runner.run(toy_config(), tmp_path / "again", device="cpu")
    assert again["selection"]["best_score"] == sel["best_score"]  # seeded and pinned order


def test_warm_start_raises_on_missing_unless_fresh(tmp_path: Path):
    m = ToyModule(toy_config())
    state = {k: v for k, v in m.state_dict().items() if not k.startswith("model.b")}
    with pytest.raises(RuntimeError, match="lacks"):
        training_runner.load_weights(m, state)
    training_runner.load_weights(m, state, fresh_prefixes=("model.b",))
    with pytest.raises(RuntimeError, match="unknown"):
        training_runner.load_weights(m, {**m.state_dict(), "model.c.weight": torch.zeros(1)})


def test_module_must_set_required_attributes():
    class Broken(BaseLightningModule):
        def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN201
            return torch.zeros(())

    with pytest.raises(AttributeError, match="must set"):
        Broken().setup("fit")


def test_gate_data_never_enters_a_test_loader():
    cfg = toy_config()
    cfg.data.test = {"cls": f"{__name__}:ToyData", "params": {"split": "held"}, "batch_size": 4}
    with pytest.raises(ValueError, match="gate data"):
        training_runner.check_test_split(cfg)
    cfg.data.test["params"]["split"] = "val"
    training_runner.check_test_split(cfg)


def test_run_record_has_git_state(tmp_path: Path):
    training_runner.run(toy_config(), tmp_path, device="cpu")
    run = json.loads((tmp_path / "run.json").read_text())
    assert "git_dirty" in run and run["git_commit"]


def test_stage_metrics_are_separate_and_do_not_shadow_train():
    from gyrorestore.training.metrics import build_stage_metrics

    holder = nn.Module()
    holder.metrics = build_stage_metrics([{"name": "m", "cls": "torchmetrics:MeanMetric"}])
    holder.train()  # nn.Module.train must still be the method
    assert holder.metrics["train"]["m"] is not holder.metrics["val"]["m"]


def test_cost_guard_aborts_past_the_cap_and_cuda_needs_a_cap(tmp_path: Path):
    from types import SimpleNamespace

    from gyrorestore.training.callbacks import CostCapError, CostGuard

    guard = CostGuard(cap_units=1.0, units_per_hour=1.7, burn_in=2, every=1)
    guard.start = 0.0
    trainer = SimpleNamespace(global_step=1, estimated_stepping_batches=1000)
    guard.on_train_batch_end(trainer)  # before the burn-in: no check
    trainer.global_step = 2
    import time

    guard.start = time.perf_counter() - 10  # 10 s for 2 steps → 1000 steps ≈ 1.4 h ≈ 2.4 units
    with pytest.raises(CostCapError, match="cap 1.0"):
        guard.on_train_batch_end(trainer)
    cfg = toy_config()
    cfg.training.allow_dirty = True
    with pytest.raises(RuntimeError, match="cost_cap"):
        training_runner.run(cfg, tmp_path, device="cuda")
    cfg.training.cost_cap = {"units": 5.0, "units_per_hour": 1.7}
    record = training_runner.run(cfg, tmp_path / "cpu", device="cpu")
    assert record["cost_cap"] == {"units": 5.0, "units_per_hour": 1.7}
