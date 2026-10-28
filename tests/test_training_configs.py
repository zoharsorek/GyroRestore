"""019 §32 configs: every config loads, every address imports, weights and monitors are valid."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from gyrorestore.training.config import apply_overrides, load_config
from gyrorestore.training.factory import import_callable
from gyrorestore.training.losses import check_weights
from gyrorestore.training.losses.chain import TERMS

_S32 = "gyrorestore.training.configs.s32"
CONFIGS = [
    f"{_S32}.warmup_recipe",
    f"{_S32}.warmup_predictor",
    f"{_S32}.warmup_predictor:get_config_fold_a",
    f"{_S32}.warmup_predictor:get_config_fold_b",
    f"{_S32}.warmup_refiner",
    f"{_S32}.joint",
]
ADDRESS_KEYS = ("runner", "lightning_module", "cls")
# terms each mode computes (ChainLightningModule.outputs → ChainLoss)
MODE_TERMS = {
    "recipe": {"recipe_mse"},
    "predictor": {"table_l1"},
    "refiner": {"image_l1"},
    "joint": {"image_l1", "table_l1"},
}


def addresses(node: Any) -> Iterator[str]:
    """Every "pkg.mod:attr" string under an address key, anywhere in the config."""
    items = (
        node.items()
        if hasattr(node, "items")
        else enumerate(node)
        if isinstance(node, list | tuple)
        else ()
    )
    for key, value in items:
        if key in ADDRESS_KEYS and isinstance(value, str):
            yield value
        elif hasattr(value, "items") or isinstance(value, list | tuple):
            yield from addresses(value)


@pytest.mark.parametrize("path", CONFIGS)
def test_config_loads_and_every_address_imports(path: str):
    cfg = load_config(path)
    found = list(addresses(cfg))
    assert cfg.lightning_module in found and cfg.runner in found
    for address in found:
        import_callable(address)


@pytest.mark.parametrize("path", CONFIGS)
def test_weights_and_monitor_match_the_mode(path: str):
    cfg = load_config(path)
    check_weights(dict(cfg.loss.weights), TERMS)
    computed = MODE_TERMS[cfg.chain.mode]
    assert cfg.training.monitor in {f"val/loss/{t}" for t in computed}
    weighted = {t for t, w in cfg.loss.weights.items() if w}
    assert weighted <= computed  # a weighted term the mode never computes would be dead config
    stopper = [c for c in cfg.callbacks if c["cls"].endswith("EarlyStopping")]
    assert len(stopper) == 1 and stopper[0]["params"]["monitor"] == cfg.training.monitor
    assert "drunet" in cfg.finetune.freeze_modules


def test_joint_freezes_recipenet_and_anchors_by_rule():
    cfg = load_config(f"{_S32}.joint")
    assert "recipe" in cfg.finetune.freeze_modules
    aux = [c for c in cfg.callbacks if c["cls"].endswith("AuxWeightCalibration")]
    assert aux and aux[0]["params"]["share"] == 0.1 and aux[0]["params"]["batches"] == 50
    assert cfg.data.train["params"]["inputs"] == "hp" and cfg.data.train["params"]["image"]


def test_paths_are_references():
    cfg = apply_overrides(load_config(f"{_S32}.warmup_refiner"), ["paths.chain=/x"])
    assert cfg.data.train["params"]["root"] == cfg.data.val["params"]["root"] == "/x"


def test_selection_never_reads_held_rows():
    for path in CONFIGS:
        cfg = load_config(path)
        assert cfg.data.val["params"]["split"] == "val"
        assert "test" not in cfg.data


@pytest.mark.skipif(not Path("~/thesis/weights/drunet_color.pth").expanduser().exists(),
                    reason="needs the DRUNet checkpoint")  # fmt: skip
def test_every_config_builds_its_module():
    from gyrorestore.training.runners.training_runner import build_lightning_module

    for path in CONFIGS:
        m = build_lightning_module(load_config(path))
        frozen = set(load_config(path).finetune.freeze_modules)
        trainable = {n.split(".")[1] for n, p in m.named_parameters() if p.requires_grad}
        assert trainable and not trainable & frozen
